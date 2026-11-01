"""
revision3_analysis.py  (JPED-26-05-3094.R2 -> R3, reviewer 1)

A. Point 1a : size of the Redlich-Kister terms vs composition (why L2 is inert).
B. Point 1b : direction of the L1beta effect on Tc and T_alpha-beta (XGBoost surrogates).
C. Point 2b : for each of the 12 literature assessments, training-domain check and the
              L1beta value at which XGBoost topology would flip (other parameters fixed).
Outputs: results/revision3/*.csv, *.png.  Run from project root with PYTHONPATH=scripts.
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import load_pickle, ensure_dir
OUT = "results/revision3"; ensure_dir(OUT)
EL = ["Mo", "Nb", "Ta", "V", "W"]

# ---------------- A. RK term magnitudes ----------------
x = np.linspace(0, 1, 100001)
f0 = x*(1-x); f1 = x*(1-x)*(1-2*x); f2 = x*(1-x)*(1-2*x)**2
print("A. max |basis|: f0=%.4f at x=%.3f ; f1=%.4f at x=%.4f ; f2=%.4f at x=%.4f" % (
    f0.max(), x[f0.argmax()], abs(f1).max(), x[abs(f1).argmax()], f2.max(), x[f2.argmax()]))
print("   f2(0.5)=%.2e, f1(0.5)=%.2e" % (np.interp(0.5, x, f2), np.interp(0.5, x, f1)))
rows = []
for L0 in (5000, 20000, 50000):
    rows.append(dict(term=f"L0={L0}", at_x05=L0*0.25, max_abs=L0*f0.max()))
rows.append(dict(term="L1=25000", at_x05=0.0, max_abs=25000*abs(f1).max()))
rows.append(dict(term="L2=3000", at_x05=0.0, max_abs=3000*f2.max()))
tA = pd.DataFrame(rows); print(tA.round(1).to_string(index=False)); tA.to_csv(f"{OUT}/rk_terms.csv", index=False)
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(x, 20000*f0, label=r"$L_0$ = 20000 J/mol")
ax.plot(x, 25000*f1, label=r"$L_1$ = 25000 J/mol")
ax.plot(x, 3000*f2, label=r"$L_2$ = 3000 J/mol")
ax.axvline(0.5, color="gray", ls=":", lw=1)
ax.set_xlabel(r"$x_{\mathrm{X}}$"); ax.set_ylabel("Contribution to excess Gibbs energy (J/mol)")
ax.legend(frameon=False); plt.tight_layout(); plt.savefig(f"{OUT}/FigS_RK_terms.png", dpi=300); plt.close()

# ---------------- models ----------------
sc_c = load_pickle("models/copt_global.pkl")["scaler"]
xgb_c = load_pickle("models/copt_models/xgb_copt_tc.pkl")
per = {e: (load_pickle(f"models/per_element/cxta_{e}_processed.pkl")["scaler"],
           load_pickle(f"models/per_element/models/xgb_cxta_{e}_tc.pkl")) for e in EL}
def tc(l0b, l1b, l2b):  return xgb_c.predict(sc_c.transform(np.column_stack([l0b, l1b, l2b])))
def tab(e, l0b, l1b, l2b, l0a):
    s, m = per[e]; return m.predict(s.transform(np.column_stack([l0b, l1b, l2b, l0a])))

# ---------------- B. L1beta direction ----------------
L1 = np.linspace(0, 25000, 251)
L1g = np.arange(0, 25001, 5000.0)   # sampled training grid: XGBoost is only informative at these values
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
recs = []
for l0b, ls in ((15000, "--"), (30000, "-")):
    n = len(L1g)
    t = tc(np.full(n, l0b), L1g, np.zeros(n)); ax[0].plot(L1g, t, ls, marker="o", color="k", label=rf"$L_0^\beta$={l0b}")
    for e in EL:
        ta = tab(e, np.full(n, l0b), L1g, np.zeros(n), np.full(n, 10000.0))
        ax[1].plot(L1g, ta, ls, marker="o", ms=3, label=f"Ti-{e}" if l0b == 30000 else None, color=f"C{EL.index(e)}")
        recs.append(dict(L0b=l0b, el=e, Tab_L1_0=ta[0], Tab_L1_25000=ta[-1], dTab=ta[-1]-ta[0],
                         Tc_L1_0=t[0], Tc_L1_25000=t[-1]))
ax[0].set_ylabel(r"$T_c^\beta$ (K)"); ax[1].set_ylabel(r"$T_{\alpha\beta}$ (K)")
for a in ax: a.set_xlabel(r"$L_1^\beta$ (J/mol)")
ax[0].legend(frameon=False); ax[1].legend(frameon=False, ncol=2, fontsize=8)
ax[1].set_title(r"$L_0^\alpha$ = 10000 J/mol, $L_2^\beta$ = 0", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/FigS_L1_effect.png", dpi=300); plt.close()
tB = pd.DataFrame(recs); print(tB.round(0).to_string(index=False)); tB.to_csv(f"{OUT}/L1_direction.csv", index=False)

# ---------------- C. literature entries ----------------
g = pd.read_csv("results/gpr_validation_final.csv")
v = pd.read_csv("data/experimental/validation_results_corrected.csv")
out = []
for _, r in g.iterrows():
    cand = v[(v.system == r.system) & ((v.l0_b-r.L0_beta).abs() < 1) & ((v.l0_a-r.L0_alpha).abs() < 1)
             & v.reference.str.startswith(str(r.reference)[:60])]
    if cand.empty: raise SystemExit(f"no match {r.system} {r.short_ref}")
    c = cand.iloc[0]; e = c.element
    l0b, l1b, l2b, l0a = c.l0_b, c.l1_b, c.l2_b, c.l0_a
    pc, pa = tc([l0b], [l1b], [l2b])[0], tab(e, [l0b], [l1b], [l2b], [l0a])[0]
    cls = "MO" if pc > pa else "SI"
    in_dom = (5000 <= l0b <= 50000) and (0 <= l1b <= 25000) and (0 <= l2b <= 3000) and (0 <= l0a <= 50000)
    # sweep L1beta from 0..25000 (training range), others fixed at literature values
    n = len(L1); t = tc(np.full(n, l0b), L1, np.full(n, l2b)); a = tab(e, np.full(n, l0b), L1, np.full(n, l2b), np.full(n, l0a))
    cl = np.where(t > a, "MO", "SI"); flip = np.where(cl != cl[0])[0]
    l1_flip = L1[flip[0]] if len(flip) else np.nan
    # evaluate at |L1| for negative L1 (Tc is exactly mirror-symmetric in L1)
    pc2 = tc([l0b], [abs(l1b)], [max(l2b, 0)])[0]; pa2 = tab(e, [l0b], [abs(l1b)], [max(l2b, 0)], [l0a])[0]
    out.append(dict(csv_xgb_Tc=c.T_copt_pred_xgb, csv_xgb_Tab=c.T_beta_pred_xgb, csv_xgb_class=c.predicted_topology_xgb, system=c.system, ref=r.short_ref, reported=r.reported_topology, L0b=l0b, L1b=l1b, L2b=l2b, L0a=l0a,
                    in_training_domain=in_dom, Tc=round(pc, 1), Tab=round(pa, 1), pred=cls,
                    correct=(cls == r.reported_topology), class_at_L1_0=cl[0], L1b_flip_up=l1_flip,
                    pred_absL1=("MO" if pc2 > pa2 else "SI")))
tC = pd.DataFrame(out); pd.set_option("display.width", 250); print(tC.to_string(index=False))
tC.to_csv(f"{OUT}/validation_L1_sensitivity.csv", index=False)
