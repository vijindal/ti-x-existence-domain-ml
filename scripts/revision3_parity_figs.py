"""Parity figures (Figures 1 and 2) from the held-out TEST set, padded to the aspect ratio of the images
currently embedded in the manuscript so that Word's left/right crops still work. Run from project root, PYTHONPATH=scripts."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from utils import load_pickle, ensure_dir
OUT = "results/revision3"; ensure_dir(OUT)
EL = ["Mo", "Nb", "Ta", "V", "W"]
def panel(ax, y, p):
    ax.scatter(y, p, alpha=0.6)
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max()); ax.plot([lo, hi], [lo, hi], "--", color="k")
    ax.set_xlabel("Reference (K)"); ax.set_ylabel("Predicted (K)"); ax.set_box_aspect(1)
def save(y, px, pg, fn, aspect):
    fig, ax = plt.subplots(1, 2, figsize=(10, 5)); panel(ax[0], y, px); panel(ax[1], y, pg); plt.tight_layout()
    tmp = f"{OUT}/{fn}"; plt.savefig(tmp, dpi=200, bbox_inches="tight"); plt.close()
    im = Image.open(tmp).convert("RGB"); W, H = im.size
    if W / H > aspect: H2, W2 = int(round(W / aspect)), W
    else: H2, W2 = H, int(round(H * aspect))
    canvas = Image.new("RGB", (W2, H2), "white"); canvas.paste(im, ((W2 - W) // 2, (H2 - H) // 2)); canvas.save(tmp)
    print(fn, canvas.size)
d = load_pickle("models/copt_global.pkl"); X, y = d["X_test"], d["y_test"]
save(y, load_pickle("models/copt_models/xgb_copt_tc.pkl").predict(X), load_pickle("models/copt_models/gp_copt_tc.pkl").predict(X), "Fig1_test_for_docx.png", 1310/650)
ys, px, pg = [], [], []
for e in EL:
    d = load_pickle(f"models/per_element/cxta_{e}_processed.pkl"); X = d["X_test"]; ys.append(d["y_test"])
    px.append(load_pickle(f"models/per_element/models/xgb_cxta_{e}_tc.pkl").predict(X)); pg.append(load_pickle(f"models/per_element/models/gp_cxta_{e}_tc.pkl").predict(X))
save(*map(np.concatenate, (ys, px, pg)), "Fig2_test_for_docx.png", 1205/590)
