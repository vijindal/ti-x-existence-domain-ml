#!/usr/bin/env python3
"""
interpretation.py

Post-evaluation interpretability and diagnostics for surrogate models trained
on COPT (consolute temperature) and CXTA (alpha-beta equilibrium boundary)
datasets. The script is intended to be run after models are trained and saved
by the training pipeline (e.g., `surrogate_models.py`).

-------------------------------------------------------------------------------
PRIMARY PURPOSE
-------------------------------------------------------------------------------
- Load trained models (XGBoost .pkl or Keras .keras/.h5) and processed data
  pickles containing validation/test sets (X_val, y_val).
- Produce diagnostic visualizations and numeric summaries that aid interpretation:
    • Parity plots (Predicted vs Actual)
    • Residual histograms
    • Feature correlation heatmaps
    • Feature importance (XGBoost native & permutation-based)
    • Partial Dependence Plots (PDP) — if sklearn supports it
    • SHAP summaries for tree models — if shap is installed
- Optionally compare two models (e.g., XGBoost vs NeuralNet) with cross-prediction
  scatterplots and side-by-side metric comparisons.
- Produce a textual, report-ready interpretation summarizing the above for use in
  Results & Discussion sections of papers or internal reports.

-------------------------------------------------------------------------------
EXPECTED INPUTS / NAMING CONVENTIONS
-------------------------------------------------------------------------------
- Trained models:
    models/copt_models/
        xgb_copt_tc.pkl
        nn_copt_tc.keras
    models/cxta_models/
        xgb_cxta_global_tc.pkl
        nn_cxta_global_tc.keras
    models/per_element/models/
        xgb_cxta_<ELEMENT>_tc.pkl
        nn_cxta_<ELEMENT>_tc.keras

- Processed data pickles (each must contain X_val and y_val (or X_test/y_test)):
    models/copt_global.pkl
    models/cxta_global.pkl
    models/per_element/cxta_<ELEMENT>_processed.pkl

-------------------------------------------------------------------------------
OUTPUTS (what the script writes and where)
-------------------------------------------------------------------------------
For a run named `<name>` (parameter passed to run_analysis), the script creates:
  results/<name>/ 
    parity_<name>_model1.png         # Predicted vs Actual for primary model
    resid_<name>_model1.png          # Residual histogram for primary model
    parity_<name>_model2.png         # (optional) Predicted vs Actual for model2
    resid_<name>_model2.png          # (optional) residual histogram for model2
    model1_vs_model2_<name>.png      # (optional) cross-model prediction scatter
    corr_<name>.png                  # Feature correlation heatmap (X)
    xgb_importance_<name>.png        # XGBoost native importance (if applicable)
    permimp_<name>_model1.png        # Permutation importance (model-agnostic)
    pdp_<feature>.png                # PDPs for requested or auto-selected features
    shap_<name>.png                  # SHAP summary plot for tree models (optional)
    metrics_summary_<name>.json      # JSON summary with metrics (R2, RMSE, MAE)
    (other intermediate PNGs and logs per settings)

Additionally:
- If `save_metrics` behavior is enabled elsewhere, metric pickles may be written adjacent to model files.
- Console logs provide a human-readable summary of metrics and warnings during execution.

-------------------------------------------------------------------------------
METRICS COMPUTED
-------------------------------------------------------------------------------
- R² (coefficient of determination)
- RMSE (root mean squared error)
- MAE (mean absolute error)
These are saved in the JSON summary and are printed to the console.

-------------------------------------------------------------------------------
OPTIONAL BEHAVIOUR / DEPENDENCIES
-------------------------------------------------------------------------------
- PDPs require `sklearn.inspection.PartialDependenceDisplay` (sklearn >= 0.24).
  If not available the script will skip PDP plotting and log a warning.
- SHAP summaries require the `shap` package. If shap is not installed, SHAP
  visualizations are skipped with a logged warning.
- Keras models require TensorFlow/Keras importability; the script guards imports
  and raises meaningful errors if unavailable when a Keras model is requested.
- Permutation importance uses `sklearn.inspection.permutation_importance`.

-------------------------------------------------------------------------------
USAGE EXAMPLE
-------------------------------------------------------------------------------
Run the default analysis that the script's `main()` defines:
    $ python interpretation.py

Or call run_analysis() directly (from a Python REPL or another script):
    run_analysis(
        model_path="models/copt_models/xgb_copt_tc.pkl",
        data_pkl="models/copt_global.pkl",
        name="COPT_all",
        model2_path="models/copt_models/nn_copt_tc.keras",
        shap_flag=True,
        pdp_features=["L0_b", "L1_b"]
    )

-------------------------------------------------------------------------------
INTERPRETATION GUIDANCE (HOW TO USE OUTPUTS)
-------------------------------------------------------------------------------
- Use parity plots to check bias and heteroscedasticity (points scatter around y=x).
- Residual histograms show error distribution; non-Gaussian tails or skew indicate
  outliers or systematic errors.
- Correlation heatmaps reveal multicollinearity — consider decorrelation or
  dimensionality reduction if high correlations exist.
- XGBoost native importance gives model-specific feature relevance; permutation
  importance provides model-agnostic confirmation.
- PDPs show marginal effects of individual features; combine PDP and SHAP for
  richer insight (SHAP explains instance-level influences, PDP shows average effect).
- The generated textual report (printed to console) is structured for direct
  inclusion into Results & Discussion sections; edit the generated text for
  domain-specific interpretation and causal claims.

-------------------------------------------------------------------------------
AUTHOR / MAINTENANCE
-------------------------------------------------------------------------------
Author : Vikas Jindal (IIT BHU)
Last Revised : 2025-10-29

"""


import os
import json
import pickle
import logging
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import load_pickle, ensure_dir

# PDP utilities (newer sklearn)
try:
    from sklearn.inspection import PartialDependenceDisplay
    _HAS_PDP = True
except Exception:
    _HAS_PDP = False

# optional shap
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

# tensorflow/keras guarded import
try:
    from tensorflow.keras.models import load_model as keras_load_model
except Exception:
    keras_load_model = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("interpretation")

RESULTS_DIR = "results"


# ----------------- Helpers ----------------- #
def load_model_any(path: str):
    lower = path.lower()
    if lower.endswith(".keras") or lower.endswith(".h5"):
        if keras_load_model is None:
            raise RuntimeError("Keras not importable in this environment.")
        return keras_load_model(path)
    else:
        # try pickle (xgboost/sklearn)
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj


def get_feature_names_from_processed(data_dict: dict) -> List[str]:
    # processed pickles created by preprocessing functions contain either:
    # 'feature_numeric' (global), 'feature_categorical_names', OR 'feature_columns' (per-element)
    if "feature_columns" in data_dict:
        return list(data_dict["feature_columns"])
    if "feature_numeric" in data_dict:
        names = list(data_dict.get("feature_numeric", []))
        # append categorical names if present
        cat = data_dict.get("feature_categorical_names", [])
        return names + list(cat)
    # fallback: if X_train present but no names, build generic names
    Xtr = data_dict.get("X_train") or data_dict.get("X_val")
    if Xtr is not None:
        n = np.array(Xtr).shape[1]
        return [f"x{i}" for i in range(n)]
    return []


def compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"R2": r2, "RMSE": rmse, "MAE": mae}


# ----------------- Plot utilities ----------------- #
def plot_parity(y_true: np.ndarray, y_pred: np.ndarray, outpath: str, title: str = "Predicted vs Actual"):
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred, alpha=0.6)
    mn = min(np.nanmin(y_true), np.nanmin(y_pred))
    mx = max(np.nanmax(y_true), np.nanmax(y_pred))
    plt.plot([mn, mx], [mn, mx], "--", color="k")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    logger.info(f"Saved parity plot: {outpath}")


def plot_residual_hist(y_true: np.ndarray, y_pred: np.ndarray, outpath: str, bins: int = 40):
    resid = y_pred - y_true
    plt.figure(figsize=(6,3))
    plt.hist(resid, bins=bins, alpha=0.8)
    plt.axvline(0, color="k", linestyle="--")
    plt.xlabel("Residual (pred - actual)")
    plt.title("Residuals histogram")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    logger.info(f"Saved residual histogram: {outpath}")


def plot_correlation_heatmap(X_df: pd.DataFrame, outpath: str):
    corr = X_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, interpolation="nearest", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns))); ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.title("Feature correlation")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    logger.info(f"Saved correlation heatmap: {outpath}")


# ----------------- Importance ----------------- #
def xgb_feature_importance_plot(xgb_model, feature_names: List[str], outpath: str, topk: int = 20):
    try:
        # xgboost native (sklearn API)
        booster = getattr(xgb_model, "get_booster", None)
        if booster:
            fmap = booster().get_score(importance_type="gain") if False else None
        # fallback to feature_importances_ attribute
        fi = getattr(xgb_model, "feature_importances_", None)
        if fi is None:
            # some XGB objects expose get_booster() then get_score()
            try:
                scores = xgb_model.get_booster().get_score(importance_type="gain")
                # map scores to list
                names, vals = zip(*sorted(scores.items(), key=lambda kv: kv[1], reverse=True))
                names = [n.replace("f", "") for n in names]  # may be 'f0','f1'...
                # create arrays aligned to feature_names if possible
                import numpy as _np
                fi = _np.zeros(len(feature_names))
                for n, v in zip(names, vals):
                    try:
                        idx = int(n)
                        if idx < len(feature_names):
                            fi[idx] = v
                    except Exception:
                        pass
            except Exception:
                raise
        importances = np.asarray(fi)
        idx = np.argsort(importances)[::-1][:topk]
        labels = [feature_names[i] if i < len(feature_names) else f"f{i}" for i in idx]
        vals = importances[idx]
        plt.figure(figsize=(6, min(4 + 0.25 * len(labels), 10)))
        plt.barh(range(len(labels))[::-1], vals, align="center")
        plt.yticks(range(len(labels))[::-1], labels)
        plt.xlabel("Importance")
        plt.title("XGBoost feature importance (top {})".format(len(labels)))
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        logger.info(f"Saved XGB feature importance: {outpath}")
    except Exception as e:
        logger.warning(f"Could not plot XGB feature importance: {e}")


def permutation_importance_plot(model, X, y, feature_names: List[str], outpath: str, n_repeats: int = 10):
    # model should have a predict(X) method
    try:
        res = permutation_importance(model, X, y, n_repeats=n_repeats, n_jobs=1, random_state=42, scoring="r2")
        idx = np.argsort(res.importances_mean)[::-1]
        labels = [feature_names[i] for i in idx]
        vals = res.importances_mean[idx]
        plt.figure(figsize=(6, min(4 + 0.25 * len(labels), 10)))
        plt.barh(range(len(labels))[::-1], vals, align="center")
        plt.yticks(range(len(labels))[::-1], labels)
        plt.xlabel("Permutation importance (mean decrease in R2)")
        plt.title("Permutation importance")
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        logger.info(f"Saved permutation importance: {outpath}")
    except Exception as e:
        logger.warning(f"Permutation importance failed: {e}")


# ----------------- PDP ----------------- #
def pdp_plots(model, X_df: pd.DataFrame, features: List[str], outdir: str):
    if not _HAS_PDP:
        logger.warning("PartialDependenceDisplay not available in this sklearn install. Skipping PDP.")
        return
    for f in features:
        if f not in X_df.columns:
            logger.warning(f"PDP: feature {f} not found in features list. Skipping.")
            continue
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            PartialDependenceDisplay.from_estimator(model, X_df, [f], ax=ax)
            outpath = os.path.join(outdir, f"pdp_{f}.png")
            plt.tight_layout()
            plt.savefig(outpath)
            plt.close()
            logger.info(f"Saved PDP: {outpath}")
        except Exception as e:
            logger.warning(f"PDP failed for {f}: {e}")


# ----------------- SHAP ----------------- #
def shap_summary_xgb(xgb_model, X_df: pd.DataFrame, outpath: str, max_display: int = 20):
    if not _HAS_SHAP:
        logger.warning("SHAP not installed; skipping SHAP summary.")
        return
    try:
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_df)
        plt.figure(figsize=(8,6))
        shap.summary_plot(shap_values, X_df, show=False, max_display=max_display)
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        logger.info(f"Saved SHAP summary: {outpath}")
    except Exception as e:
        logger.warning(f"SHAP summary failed: {e}")


# ----------------- Main driver ----------------- #
def run_analysis(model_path: str,
                 data_pkl: str,
                 name: str,
                 model2_path: Optional[str] = None,
                 shap_flag: bool = False,
                 pdp_features: Optional[List[str]] = None):
    logger.info(f"Running interpretation for {name}")
    outdir = os.path.join(RESULTS_DIR, name)
    ensure_dir(outdir)

    # Load processed data
    data = load_pickle(data_pkl)
    feature_names = get_feature_names_from_processed(data)
    X_val = data.get("X_val")
    if X_val is None:
        X_val = data.get("X_test")
    y_val = data.get("y_val")
    if y_val is None:
        y_val = data.get("y_test")
    if X_val is None or y_val is None:
        raise RuntimeError("Processed data missing X_val/y_val (or X_test/y_test).")
    X_val = np.array(X_val)
    y_val = np.array(y_val)
    # DataFrame view for PDP/corr
    X_df = pd.DataFrame(X_val, columns=feature_names)
    # Convert to numeric, handling scientific notation and brackets
    # Convert to numeric, handling scientific notation and brackets (elementwise)
    # robust vectorized cleaning (strip surrounding brackets then coerce)
    # 1) stringify
    X_df = X_df.astype(str)
    # 2) remove leading '[' and trailing ']' with optional spaces
    X_df = X_df.replace(r'^\s*\[|\]\s*$', '', regex=True)
    # 3) strip spaces and coerce column-wise
    X_df = X_df.apply(lambda col: pd.to_numeric(col.str.strip(), errors='coerce'))
    # 4) decide how to handle NaNs: fill or keep
    X_df = X_df.fillna(0.0)   # or .fillna(np.nan) if you prefer to keep missingness

    # Load model1
    model1 = load_model_any(model_path)
    # If pickled object is dict (not a model) raise
    if isinstance(model1, dict) and not hasattr(model1, "predict"):
        raise RuntimeError(f"Model file {model_path} is a pickle but not a model object.")

    # Predict & basic metrics
    y_pred1 = np.array(model1.predict(X_val)).reshape(-1)
    metrics1 = compute_basic_metrics(y_val, y_pred1)
    logger.info(f"Model1 metrics: {metrics1}")

    # Save parity/residual for model1
    plot_parity(y_val, y_pred1, os.path.join(outdir, f"parity_{name}_model1.png"),
                title=f"{name} - model1 parity")
    plot_residual_hist(y_val, y_pred1, os.path.join(outdir, f"resid_{name}_model1.png"))

    # Correlation heatmap (from X_df)
    try:
        plot_correlation_heatmap(X_df, os.path.join(outdir, f"corr_{name}.png"))
    except Exception as e:
        logger.warning(f"Correlation heatmap failed: {e}")

    # Importance plots
    # If xgboost model: try native importance
    mbase = os.path.basename(model_path).lower()
    if "xgb" in mbase or "xgboost" in str(type(model1)).lower():
        try:
            xgb_feature_importance_plot(model1, feature_names, os.path.join(outdir, f"xgb_importance_{name}.png"))
        except Exception as e:
            logger.warning(f"XGB importance failed: {e}")
    # Permutation importance (model-agnostic)
    permutation_importance_plot(model1, X_val, y_val, feature_names, os.path.join(outdir, f"permimp_{name}_model1.png"))

    # PDP: choose features
    if pdp_features:
        pdp_plots(model1, X_df, pdp_features, outdir)
    else:
        # default top-2 by permutation importance
        try:
            res = permutation_importance(model1, X_val, y_val, n_repeats=6, random_state=42, n_jobs=1, scoring="r2")
            idx = np.argsort(res.importances_mean)[::-1][:2]
            top_feats = [feature_names[i] for i in idx]
            pdp_plots(model1, X_df, top_feats, outdir)
        except Exception as e:
            logger.debug(f"PDP auto-select failed: {e}")

    # SHAP optional (best for tree models)
    if shap_flag and ("xgb" in mbase or "xgboost" in str(type(model1)).lower()):
        try:
            shap_summary_xgb(model1, X_df, os.path.join(outdir, f"shap_{name}.png"))
        except Exception as e:
            logger.warning(f"SHAP failed: {e}")

    # If second model provided, compare predictions
    compare_metrics = None
    if model2_path:
        model2 = load_model_any(model2_path)
        if isinstance(model2, dict) and not hasattr(model2, "predict"):
            logger.warning(f"Model2 file {model2_path} is a dict; skipping model2 comparison.")
        else:
            y_pred2 = np.array(model2.predict(X_val)).reshape(-1)
            metrics2 = compute_basic_metrics(y_val, y_pred2)
            logger.info(f"Model2 metrics: {metrics2}")
            # parity of model2
            plot_parity(y_val, y_pred2, os.path.join(outdir, f"parity_{name}_model2.png"),
                        title=f"{name} - model2 parity")
            plot_residual_hist(y_val, y_pred2, os.path.join(outdir, f"resid_{name}_model2.png"))

            # cross-model scatter
            plt.figure(figsize=(5,5))
            plt.scatter(y_pred1, y_pred2, alpha=0.6)
            mn = min(np.nanmin(y_pred1), np.nanmin(y_pred2))
            mx = max(np.nanmax(y_pred1), np.nanmax(y_pred2))
            plt.plot([mn, mx], [mn, mx], "--", color="k")
            plt.xlabel("Pred model1"); plt.ylabel("Pred model2")
            plt.title(f"{name} - model1 vs model2")
            plt.tight_layout()
            cross_path = os.path.join(outdir, f"model1_vs_model2_{name}.png")
            plt.savefig(cross_path); plt.close()
            logger.info(f"Saved model-vs-model plot: {cross_path}")
            compare_metrics = {"model1": metrics1, "model2": metrics2}

    # Save a small JSON summary of computed metrics
    summary = {"model1_path": model_path, "metrics_model1": metrics1, "model2_path": model2_path, "metrics_model2": compare_metrics}
    with open(os.path.join(outdir, f"metrics_summary_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved metrics summary JSON to {os.path.join(outdir, f'metrics_summary_{name}.json')}")

    logger.info(f"Interpretation finished for {name} -> outputs in {outdir}")

    # --- Generate report-ready interpretation and print ---
    report_text = generate_report_ready_interpretation(
        y_true=y_val,
        y_pred=y_pred1,
        X_df=X_df,
        feature_importances=getattr(model1, "feature_importances_", None),
        model_name="Model1",
        comparison_pred=np.array(model2.predict(X_val)).reshape(-1) if (model2_path and compare_metrics) else None,
        comparison_name="Model2" if model2_path else None,
        pdp_trends=None
    )

    # Print report on screen
    print("\n" + report_text + "\n")


# ----------------- Report-ready textual interpretation ----------------- #
def generate_report_ready_interpretation(y_true, y_pred, X_df=None, feature_importances=None, 
                                         model_name="Model", comparison_pred=None, comparison_name="Model2",
                                         pdp_trends=None, top_n_corr=5, top_n_features=5):
    """
    Generate a detailed, report-ready textual interpretation of model outputs, including:
    - Performance metrics
    - Parity and residual analysis
    - Feature correlations
    - Feature importance
    - Partial dependence plots
    - Model comparison
    """
    from scipy.stats import skew, kurtosis
    import numpy as np
    import pandas as pd
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    interpretation = []

    # ----- Performance & Parity -----
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    interpretation.append(
        f"**{model_name} Performance:**\n"
        f"- R² = {r2:.4f}, RMSE = {rmse:.3f}, MAE = {mae:.3f}\n"
        "The parity plot indicates how well predicted values align with actual measurements. "
        "Points closely following the y=x line reflect accurate predictions. Deviations may suggest bias "
        "in certain ranges of the target variable."
    )

    # ----- Residual Analysis -----
    resid = y_pred - y_true
    resid_mean = np.mean(resid)
    resid_std = np.std(resid)
    resid_skew = skew(resid)
    resid_kurt = kurtosis(resid)
    hetero = "possible heteroscedasticity (residual spread varies with target)" if np.corrcoef(y_pred, resid)[0,1]**2 > 0.1 else "residuals show no strong dependence on predicted values"
    interpretation.append(
        f"**Residuals Analysis:**\n"
        f"- Mean = {resid_mean:.3f}, Std = {resid_std:.3f}, Skew = {resid_skew:.3f}, Kurtosis = {resid_kurt:.3f}\n"
        f"- {hetero}\n"
        "Residual histogram provides insight into prediction errors. Ideally, residuals are symmetrically distributed around zero."
    )

    # ----- Correlation -----
    if X_df is not None:
        corr_matrix = X_df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr_pairs = upper.stack().sort_values(ascending=False)
        top_corr_pairs = high_corr_pairs.head(top_n_corr)
        corr_text = ', '.join([f"{a[0]} & {a[1]} = {v:.2f}" for a,v in top_corr_pairs.items()])
        interpretation.append(
            f"**Feature Correlation:**\n"
            f"Top {top_n_corr} correlated feature pairs: {corr_text}\n"
            "High correlations may indicate multicollinearity, which can affect model stability and interpretability."
        )

    # ----- Feature Importance -----
    if feature_importances is not None:
        if isinstance(feature_importances, dict):
            sorted_features = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
        else:
            sorted_features = sorted(zip(X_df.columns, feature_importances), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n_features]
        top_feats_text = ', '.join([f"{f[0]} ({f[1]:.3f})" for f in top_features])
        interpretation.append(
            f"**Feature Importance:**\n"
            f"The most influential features for {model_name} are: {top_feats_text}\n"
            "These features have the greatest impact on model predictions."
        )

    # ----- PDP Trends -----
    if pdp_trends:
        pdp_texts = [f"{feat}: {trend}" for feat, trend in pdp_trends.items()]
        interpretation.append(
            "**Partial Dependence Plots (PDP) Insights:**\n" + "\n".join(pdp_texts)
        )
    elif X_df is not None and feature_importances is not None:
        top_feature_name = top_features[0][0]
        interpretation.append(
            f"**Partial Dependence Plots (PDP):**\nPDP for top features (e.g., {top_feature_name}) reveal how changes in a feature affect predictions while marginalizing others. "
            "Trends can be monotonic, U-shaped, or complex."
        )

    # ----- Model Comparison -----
    if comparison_pred is not None:
        r2_comp = r2_score(y_true, comparison_pred)
        rmse_comp = np.sqrt(mean_squared_error(y_true, comparison_pred))
        mae_comp = mean_absolute_error(y_true, comparison_pred)
        agreement = np.corrcoef(y_pred, comparison_pred)[0,1]
        interpretation.append(
            f"**Model Comparison ({model_name} vs {comparison_name}):**\n"
            f"{comparison_name} metrics: R² = {r2_comp:.4f}, RMSE = {rmse_comp:.3f}, MAE = {mae_comp:.3f}\n"
            f"Predictions agreement between models: r = {agreement:.3f}\n"
            "The model comparison plot shows how predictions differ across models, highlighting systematic biases or discrepancies."
        )

    return "\n\n".join(interpretation)


def main():
    # Run for COPT with defaults
    copt_model = "models/copt_models/xgb_copt_tc.pkl"
    copt_model2 = "models/copt_models/nn_copt_tc.keras"
    copt_data = "models/copt_global.pkl"
    copt_name = "COPT_all"
    shap = True
    features = None

    run_analysis(
        copt_model,
        copt_data,
        copt_name,
        model2_path=copt_model2,
        shap_flag=shap,
        pdp_features=features
    )

    # Run for CXTA with defaults
    cxta_model = "models/cxta_models/xgb_cxta_global_tc.pkl"
    cxta_model2 = "models/cxta_models/nn_cxta_global_tc.keras"
    cxta_data = "models/cxta_global.pkl"
    cxta_name = "CXTA_all"

    run_analysis(
        cxta_model,
        cxta_data,
        cxta_name,
        model2_path=cxta_model2,
        shap_flag=shap,
        pdp_features=features
    )

if __name__ == "__main__":
    main()
