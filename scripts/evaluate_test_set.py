"""
evaluate_test_set.py

Revision 3 (reviewer Point 3): report surrogate performance on the held-out
TEST split instead of the validation split. The validation split was used
for hyperparameter tuning / model selection, so test metrics are the
unbiased estimate.

Outputs
  results/test_set_metrics.csv       (Table 1 on test set, plus validation for comparison)
  results/Fig1_Tbeta_parity.png      (test set; previous validation version backed up as *_val.png)
  results/Fig2_Talphabeta_parity.png (test set; previous validation version backed up as *_val.png)
Run from project root.
"""
import os, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import load_pickle

ELEMENTS = ["Mo", "Nb", "Ta", "V", "W"]

def m(y, p):
    return dict(R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAE=mean_absolute_error(y, p), N=len(y))

def parity(ax, y, p):
    ax.scatter(y, p, alpha=0.6)
    lo, hi = min(np.nanmin(y), np.nanmin(p)), max(np.nanmax(y), np.nanmax(p))
    ax.plot([lo, hi], [lo, hi], "--", color="k")
    ax.set_xlabel("Reference (K)"); ax.set_ylabel("Predicted (K)")

rows = []
store = {}
for split in ("val", "test"):
    d = load_pickle("models/copt_global.pkl")
    X, y = d[f"X_{split}"], d[f"y_{split}"]
    px = load_pickle("models/copt_models/xgb_copt_tc.pkl").predict(X)
    pg = load_pickle("models/copt_models/gp_copt_tc.pkl").predict(X)
    store[(split, "Tc")] = (y, px, pg)
    for name, p in (("XGB", px), ("GPR", pg)):
        rows.append(dict(split=split, target="Tc", system="global", model=name, **m(y, p)))
    ys, pxs, pgs = [], [], []
    for e in ELEMENTS:
        d = load_pickle(f"models/per_element/cxta_{e}_processed.pkl")
        X, y = d[f"X_{split}"], d[f"y_{split}"]
        px = load_pickle(f"models/per_element/models/xgb_cxta_{e}_tc.pkl").predict(X)
        pg = load_pickle(f"models/per_element/models/gp_cxta_{e}_tc.pkl").predict(X)
        for name, p in (("XGB", px), ("GPR", pg)):
            rows.append(dict(split=split, target="Tab", system=f"Ti-{e}", model=name, **m(y, p)))
        ys.append(y); pxs.append(px); pgs.append(pg)
    y, px, pg = map(np.concatenate, (ys, pxs, pgs))
    store[(split, "Tab")] = (y, px, pg)
    for name, p in (("XGB", px), ("GPR", pg)):
        rows.append(dict(split=split, target="Tab", system="pooled", model=name, **m(y, p)))

df = pd.DataFrame(rows)
df.to_csv("results/test_set_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(df.round({"R2": 4, "RMSE": 1, "MAE": 1}).to_string(index=False))

for fn in ("Fig1_Tbeta_parity", "Fig2_Talphabeta_parity"):
    src = f"results/{fn}.png"; bak = f"results/{fn}_val.png"
    if os.path.exists(src) and not os.path.exists(bak):
        shutil.copy(src, bak)
for key, fn in (("Tc", "Fig1_Tbeta_parity"), ("Tab", "Fig2_Talphabeta_parity")):
    y, px, pg = store[("test", key)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    parity(ax[0], y, px); parity(ax[1], y, pg)
    plt.tight_layout(); plt.savefig(f"results/{fn}.png", dpi=300, bbox_inches="tight"); plt.close()
print("figures saved")
