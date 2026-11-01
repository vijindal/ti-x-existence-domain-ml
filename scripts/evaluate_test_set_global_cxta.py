"""Test-set metrics for the GLOBAL T_alpha-beta models (Table 1 'global' row) and
per-element outlier diagnostics. Appends to results/test_set_metrics.csv. Run from project root."""
import numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import load_pickle
d = load_pickle("models/cxta_global.pkl")
rows = []
for split in ("val", "test"):
    X, y = d[f"X_{split}"], d[f"y_{split}"]
    for name, f in (("XGB", "xgb_cxta_global_tc.pkl"), ("GPR", "gp_cxta_global_tc.pkl")):
        p = load_pickle(f"models/cxta_models/{f}").predict(X)
        rows.append(dict(split=split, target="Tab", system="global", model=name,
                         R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                         MAE=mean_absolute_error(y, p), N=len(y)))
        if split == "test":
            r = p - y; k = np.argsort(-abs(r))[:3]
            print(name, "top residuals (K):", np.round(r[k], 1), "ref:", np.round(y[k], 0))
df = pd.DataFrame(rows); print(df.round(4).to_string(index=False))
old = pd.read_csv("results/test_set_metrics.csv")
old = old[~((old.system == "global") & (old.target == "Tab"))]
pd.concat([old, df]).to_csv("results/test_set_metrics.csv", index=False)
