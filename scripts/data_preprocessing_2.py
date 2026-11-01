#!/usr/bin/env python3
"""
data_preprocessing_minimal_full.py

Minimal preprocessing pipeline for inputs with columns:
Element1, L0_b, L1_b, L2_b, L0_a, T_beta, T_copt

Features / behavior:
- Lowercases columns on load for robustness.
- Minimal defensive checks (will raise on truly missing columns).
- Compact global CXTA prep using pandas.get_dummies + StandardScaler.
- Simple existence-domain computed directly from the full dataset.
"""

import os
import logging

from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from utils import save_pickle

# --- config / hardcoded names (lowercase expected) ---
ELEMENT_COL = "element1"
COPT_FEATURES = ["l0_b", "l1_b", "l2_b"]
CXTA_FEATURES = ["l0_b", "l1_b", "l2_b", "l0_a"]
COPT_TARGET = "t_copt"
CXTA_TARGET = "t_beta"

# --- logging ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------
# Basic IO / util functions
# ---------------------------
def split_data(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    Standard two-step split -> train / (val + train) -> val / test
    """
    if len(X) < 3:
        raise ValueError("Need at least 3 samples to split.")
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    val_rel = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_rel, random_state=random_state)
    logger.info(f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------
# Loading & simple cleaning
# ---------------------------
def load_and_basic_clean(path):
    """
    Load CSV, lowercase columns, return full df and numeric-only copies (two identical copies)
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    if ELEMENT_COL in df.columns:
        df[ELEMENT_COL] = df[ELEMENT_COL].astype(str)
    logger.info(f"Loaded {len(df)} rows from {path}")
    df_num = df.select_dtypes(include=[np.number]).copy()
    return df, df_num.copy(), df_num.copy()


# ---------------------------
# Outlier detection (simple)
# ---------------------------
def detect_outliers_mask(df_num, feature_cols, contamination=0.05, random_state=42):
    """
    Return boolean pd.Series aligned to df_num.index: True=inlier, False=outlier.
    """
    X = df_num[feature_cols].values
    if X.size == 0 or len(df_num) == 0:
        return pd.Series(True, index=df_num.index)
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    mask = pd.Series(iso.fit_predict(X) == 1, index=df_num.index)
    logger.info(f"Outlier mask: {mask.sum()} inliers / {len(mask)} total")
    return mask


# ---------------------------
# Per-element CXTA (minimal)
# ---------------------------
def prepare_per_element_cxta(df_full, df_cxta_num, outdir="models/per_element"):
    """
    For each element in df_full[element1], prepare per-element CXTA train/val/test splits,
    scale numeric features with StandardScaler and pickle per-element dicts.
    """
    os.makedirs(outdir, exist_ok=True)
    df = df_cxta_num.copy()
    # coerce numeric columns and target
    df[CXTA_FEATURES] = df[CXTA_FEATURES].apply(lambda c: pd.to_numeric(c, errors="coerce"))
    df[CXTA_TARGET] = pd.to_numeric(df[CXTA_TARGET], errors="coerce")
    df = df.dropna(subset=CXTA_FEATURES + [CXTA_TARGET]).copy()

    # align element names from full dataframe (index alignment)
    if ELEMENT_COL in df_full.columns:
        df[ELEMENT_COL] = df_full[ELEMENT_COL].reindex(df.index).fillna("unknown").astype(str)
    else:
        df[ELEMENT_COL] = "unknown"

    scaler_cls = StandardScaler
    saved = {}
    for elem, g in df.groupby(ELEMENT_COL):
        if len(g) < 3:
            logger.info(f"Skipping element {elem}: only {len(g)} samples (<3).")
            continue
        X = g[CXTA_FEATURES].astype(float).values
        y = g[CXTA_TARGET].astype(float).values
        scaler = scaler_cls().fit(X)
        Xs = scaler.transform(X)
        Xtr, Xv, Xt, ytr, yv, yt = split_data(Xs, y)
        out = {
            "element": elem,
            "n_total": len(g),
            "feature_columns": CXTA_FEATURES,
            "scaler": scaler,
            "X_train": Xtr, "X_val": Xv, "X_test": Xt,
            "y_train": ytr, "y_val": yv, "y_test": yt,
        }
        p = os.path.join(outdir, f"cxta_{str(elem).replace('/', '_')}_processed.pkl")
        save_pickle(out, p)
        saved[elem] = p
    logger.info("Per-element CXTA processing complete.")
    return saved


# ---------------------------
# Global CXTA (minimal) using get_dummies
# ---------------------------
def prepare_global_cxta_minimal(df_full, df_cxta_num, feature_cols=None,
                                target_col=CXTA_TARGET, element_col=ELEMENT_COL,
                                scale_method="standard", outpath="models/cxta_global.pkl"):
    """
    Compact global CXTA preparation:
    - numeric coercion + dropna
    - StandardScaler for numeric features
    - pandas.get_dummies for element categorical (records column names)
    - stack numeric + categorical arrays, split, and save pickle
    """
    if feature_cols is None:
        feature_cols = CXTA_FEATURES

    df_full_local = df_full.copy()
    df_full_local.columns = df_full_local.columns.str.strip().str.lower()
    df = df_cxta_num.copy()
    df.columns = df.columns.str.strip().str.lower()

    # Coerce + dropna
    df[feature_cols] = df[feature_cols].apply(lambda c: pd.to_numeric(c, errors="coerce"))
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=feature_cols + [target_col]).copy()

    # align element labels (from full df)
    df[element_col] = df_full_local[element_col].reindex(df.index).fillna("unknown").astype(str)

    # numeric scaling
    X_num = df[feature_cols].astype(float).values
    scaler = StandardScaler().fit(X_num) if scale_method == "standard" else StandardScaler().fit(X_num)
    Xs = scaler.transform(X_num)

    # categorical encoding with deterministic columns
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(df[[element_col]])
    X_cat = encoder.transform(df[[element_col]])
    cat_names = [f"{element_col}_{c}" for c in encoder.categories_[0]]
    X_cat_df = pd.DataFrame(X_cat, columns=cat_names, index=df.index)

    X_comb = np.hstack([Xs, X_cat]).astype(float)
    y = df[target_col].astype(float).values

    Xtr, Xv, Xt, ytr, yv, yt = split_data(X_comb, y)

    out = {
        "feature_numeric": feature_cols,
        "feature_categorical_names": cat_names,
        "scaler": scaler,
        "encoder": encoder,
        "X_train": Xtr, "X_val": Xv, "X_test": Xt,
        "y_train": ytr, "y_val": yv, "y_test": yt,
        "n_total": len(df),
    }
    save_pickle(out, outpath)
    logger.info("Global CXTA processing complete.")
    return outpath


# ---------------------------
# COPT preparation (minimal)
# ---------------------------
def prepare_copt(df_copt_num, feature_cols=None, target_col=COPT_TARGET, outpath="models/copt_global.pkl"):
    if feature_cols is None:
        feature_cols = COPT_FEATURES
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)

    df = df_copt_num.copy()
    df[feature_cols] = df[feature_cols].apply(lambda c: pd.to_numeric(c, errors="coerce"))
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=feature_cols + [target_col]).copy()

    X = df[feature_cols].astype(float).values
    y = df[target_col].astype(float).values

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    Xtr, Xv, Xt, ytr, yv, yt = split_data(Xs, y)

    out = {
        "feature_numeric": feature_cols,
        "scaler": scaler,
        "X_train": Xtr, "X_val": Xv, "X_test": Xt,
        "y_train": ytr, "y_val": yv, "y_test": yt,
        "n_total": len(df),
    }
    save_pickle(out, outpath)
    logger.info("COPT processing complete.")
    return outpath


# ---------------------------
# Pearson correlation plot
# ---------------------------
def plot_pearson_correlation_matrix(X_df, y_true, y_name="T", outpath="pearson_corr_heatmap.png"):
    """
    Compute and save Pearson correlation heatmap for X_df + y_true
    """
    if isinstance(y_true, np.ndarray):
        y_true = pd.Series(y_true, name=y_name)
    full_df = pd.concat([X_df.reset_index(drop=True), y_true.reset_index(drop=True)], axis=1)
    corr_matrix = full_df.corr(method="pearson")
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", vmin=-1, vmax=1)
    plt.title("Pearson correlation")
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()
    logger.info(f"Saved Pearson correlation heatmap to {outpath}")
    return corr_matrix


def simple_existence_domain_full(
    df_full,
    element_col=ELEMENT_COL,
    t_copt_col=COPT_TARGET,
    t_beta_col=CXTA_TARGET,
    save_maps=True,
    outdir="models/simple_domains",
    grid_step=500,
    marker_size=48,
):
    """
    Compute topology directly on the original full dataframe, 
    but only for rows where L1_b = L2_b = 0.

    Topology:
        'MO' if T_copt > T_beta
        'SI' otherwise

    Generates per-element scatter maps (no background fill).
    """
    df = df_full.copy()
    df.columns = df.columns.str.strip().str.lower()

    required = {element_col, t_copt_col, t_beta_col, "l1_b", "l2_b"}
    if not required.issubset(set(df.columns)):
        missing = required.difference(set(df.columns))
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # 🔹 Use only data with L1_b = L2_b = 0
    df = df.query("l1_b == 0 and l2_b == 0").reset_index(drop=True)
    if df.empty:
        logger.warning("No rows with L1_b = L2_b = 0 found; returning empty dataframe.")
        return df

    # classify existence domain
    df["topology"] = np.where(df[t_copt_col] > df[t_beta_col], "MO", "SI")
    logger.info("Topology classification added to dataframe (topology column).")

    if save_maps:
        os.makedirs(outdir, exist_ok=True)

        if "l0_a" in df.columns and "l0_b" in df.columns:
            # round to grid
            df["L0_a_grid"] = np.round(df["l0_a"] / grid_step) * grid_step
            df["L0_b_grid"] = np.round(df["l0_b"] / grid_step) * grid_step

            from matplotlib.colors import ListedColormap
            from matplotlib.patches import Patch

            cmap = ListedColormap(["#1f77b4", "#d62728"])  # SI=blue, MO=red
            legend_handles = [
                Patch(color="#1f77b4", label="SI"),
                Patch(color="#d62728", label="MO"),
            ]
            topo_map = {"SI": 0, "MO": 1}

            for elem, g in df.groupby(element_col):
                sub = g.dropna(subset=["L0_a_grid", "L0_b_grid", t_copt_col, t_beta_col]).copy()
                if sub.empty:
                    logger.info(f"No valid points for element {elem}; skipping.")
                    continue

                xs = sub["L0_a_grid"].values
                ys = sub["L0_b_grid"].values
                codes = sub["topology"].map(topo_map).values.astype(int)

                plt.figure(figsize=(5, 5))
                plt.scatter(
                    xs, ys, c=codes, cmap=cmap, marker="s",
                    s=marker_size, edgecolors="none", rasterized=True
                )
                plt.xlabel("L0_a")
                plt.ylabel("L0_b")
                plt.title(f"{elem}-Ti (L1_b=L2_b=0)")
                plt.legend(handles=legend_handles, loc="upper right", frameon=True)
                plt.gca().set_aspect("equal", adjustable="box")
                plt.tight_layout()

                safe = str(elem).replace("/", "_").replace(" ", "_")
                plt.savefig(os.path.join(outdir, f"{safe}_simple.png"), dpi=200)
                plt.close()
        else:
            logger.info("L0_a/L0_b columns not found; skipping map generation.")
        logger.info(f"Saved simple domain maps to {outdir}")

    return df



# ---------------------------
# main pipeline
# ---------------------------
def main():
    merged = "data/parsed_results.csv"
    outdir = "models"
    os.makedirs(outdir, exist_ok=True)

    df_full, df_copt_num, df_cxta_num = load_and_basic_clean(merged)

    # simple outlier masks
    try:
        mask_copt = detect_outliers_mask(df_copt_num, COPT_FEATURES)
        df_copt_filtered = df_copt_num.loc[mask_copt].copy()
    except Exception as e:
        logger.info(f"COPT outlier detection failed: {e}")
        df_copt_filtered = df_copt_num.copy()

    try:
        mask_cxta = detect_outliers_mask(df_cxta_num, CXTA_FEATURES)
        df_cxta_filtered = df_cxta_num.loc[mask_cxta].copy()
    except Exception as e:
        logger.info(f"CXTA outlier detection failed: {e}")
        df_cxta_filtered = df_cxta_num.copy()

    # align element1 for CXTA filtered
    if ELEMENT_COL in df_full.columns:
        df_cxta_filtered[ELEMENT_COL] = df_full[ELEMENT_COL].reindex(df_cxta_filtered.index).fillna("unknown").astype(str)

    # save cleaned numeric subsets (optional)
    df_copt_filtered.to_excel(os.path.join(outdir, "copt_cleaned.xlsx"), index=False)
    df_cxta_filtered.to_excel(os.path.join(outdir, "cxta_cleaned.xlsx"), index=False)
    logger.info("Saved cleaned numeric subsets.")

    # per-element CXTA
    per_element_results = prepare_per_element_cxta(df_full, df_cxta_filtered, outdir=os.path.join(outdir, "per_element"))

    # global CXTA (minimal)
    cxta_global_path = prepare_global_cxta_minimal(df_full, df_cxta_filtered,
                                                  outpath=os.path.join(outdir, "cxta_global.pkl"))

    # COPT
    copt_global_path = prepare_copt(df_copt_filtered, outpath=os.path.join(outdir, "copt_global.pkl"))

    # plots: Pearson correlation matrices (safe wrapped)
    try:
        plot_pearson_correlation_matrix(df_copt_filtered[COPT_FEATURES], df_copt_filtered[COPT_TARGET],
                                        y_name="T_copt", outpath=os.path.join(outdir, "pearson_corr_copt.png"))
    except Exception as e:
        logger.info(f"Skipping COPT correlation plot: {e}")

    try:
        plot_pearson_correlation_matrix(df_cxta_filtered[CXTA_FEATURES], df_cxta_filtered[CXTA_TARGET],
                                        y_name="T_beta", outpath=os.path.join(outdir, "pearson_corr_cxta.png"))
    except Exception as e:
        logger.info(f"Skipping CXTA correlation plot: {e}")

    # simple existence domain from full dataset (adds topology column; saves per-element maps)
    df_with_topology = simple_existence_domain_full(df_full, save_maps=True,
                                                    outdir=os.path.join(outdir, "simple_domains"))
    # save dataframe with topology
    df_with_topology.to_csv(os.path.join(outdir, "full_with_topology.csv"), index=False)
    logger.info("Saved full dataset with topology column.")

    # done
    logger.info("All requested preprocessing finished.")
    logger.info(f"Artifacts: cxta_global={cxta_global_path}, copt_global={copt_global_path}, per_element_count={len(per_element_results)}")


if __name__ == "__main__":
    main()
