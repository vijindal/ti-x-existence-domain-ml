"""Smooth (GPR) estimate of the L1beta at which topology flips, for the 12 literature entries
with on-slice (|L1b|<=3000) parameters. Complements the XGBoost estimate, which is quantised by the 5000 J/mol training grid.
Run from project root with PYTHONPATH=scripts."""
import numpy as np, pandas as pd
from utils import load_pickle
t = pd.read_csv("results/revision3/validation_L1_sensitivity.csv")
sc_c = load_pickle("models/copt_global.pkl")["scaler"]
gp_c = load_pickle("models/copt_models/gp_copt_tc.pkl"); xg_c = load_pickle("models/copt_models/xgb_copt_tc.pkl")
L1 = np.arange(0, 25001, 100.0); n = len(L1)
out = []
for _, r in t.iterrows():
    e = r.system.split("-")[0] if r.system.startswith(("Mo","Nb","Ta","W","V")) and r.system.split("-")[0] != "Ti" else r.system.split("-")[0]
    e = {"Nb-Ti":"Nb","Mo-Ti":"Mo","Ta-Ti":"Ta","V-Ti":"V","W-Ti":"W"}[r.system]
    d = load_pickle(f"models/per_element/cxta_{e}_processed.pkl"); sc = d["scaler"]
    gp = load_pickle(f"models/per_element/models/gp_cxta_{e}_tc.pkl"); xg = load_pickle(f"models/per_element/models/xgb_cxta_{e}_tc.pkl")
    Xc = sc_c.transform(np.column_stack([np.full(n, r.L0b), L1, np.full(n, r.L2b)]))
    Xa = sc.transform(np.column_stack([np.full(n, r.L0b), L1, np.full(n, r.L2b), np.full(n, r.L0a)]))
    res = {}
    for nm, mc, ma in (("gpr", gp_c, gp), ("xgb", xg_c, xg)):
        D = mc.predict(Xc) - ma.predict(Xa)   # >0 means MO
        res[nm] = D
    row = dict(ref=r.ref, L1b_reported=r.L1b)
    for nm, D in res.items():
        row[f"{nm}_gap_L1_0"] = round(float(D[0]), 0)
        row[f"{nm}_gap_L1_2500"] = round(float(D[25]), 0)
        row[f"{nm}_gap_L1_5000"] = round(float(D[50]), 0)
        s = np.sign(D); fl = np.where(s != s[0])[0]
        row[f"{nm}_L1_flip"] = float(L1[fl[0]]) if len(fl) else np.nan
    out.append(row)
o = pd.DataFrame(out); pd.set_option("display.width", 250); print(o.to_string(index=False))
o.to_csv("results/revision3/validation_L1_flip_gpr_xgb.csv", index=False)
