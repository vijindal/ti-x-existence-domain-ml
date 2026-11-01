#!/usr/bin/env python3
#!/usr/bin/env python3
"""
topology_classifier.py

Explicit topology classification for Ti–X binary phase diagrams using trained
surrogate models. The script predicts consolute (T_copt) and α–β transus (T_beta)
temperatures with saved surrogate models and classifies topology as either:

  • Monotectoid (MO) — when T_copt > T_beta (beta miscibility gap intersects α–β boundary)
  • Simple Isomorphous (SI) — otherwise (no intersection)

-------------------------------------------------------------------------------
PRIMARY PURPOSE
-------------------------------------------------------------------------------
- Use trained surrogate models (XGBoost or Keras NN) to predict thermodynamic
  quantities (T_copt and T_beta) from input energetic descriptors (L0_b, L1_b, L2_b, L0_a).
- Apply a simple, physically motivated decision rule to classify the topology.
- Support both:
    • single-point classification (evaluate one set of parameters),
    • parameter-space sweeps (generate 2D existence-domain maps showing SI vs MO).
- Support both global models and per-element CXTA models (prefer per-element when present).

-------------------------------------------------------------------------------
EXPECTED INPUTS / NAMING CONVENTIONS
-------------------------------------------------------------------------------
The script integrates with the output of the preprocessing & training pipeline
(see `data_preprocessing.py` and `surrogate_models.py`). Expected files:

Processed data:
  processed/copt_global.pkl                # must contain scaler, X_val/X_train etc.
  processed/cxta_global.pkl                # for global CXTA (may include encoder)
  processed/per_element/cxta_<ELEMENT>_processed.pkl
    (each per-element pickle should include scaler, X_val / y_val, feature ordering)

Saved models:
  processed/copt_models/
    xgb_copt_tc.pkl          (XGBoost) or
    nn_copt_tc.keras         (Keras)
  processed/cxta_models/
    xgb_cxta_global_tc.pkl
    nn_cxta_global_tc.keras
  processed/per_element/models/
    xgb_cxta_<ELEMENT>_tc.pkl
    nn_cxta_<ELEMENT>_tc.keras

Naming conventions matter: `find_model_path()` searches common patterns like
"xgb_copt_tc.pkl" and "<modeltype>_<name>_tc.*". If your files differ, update the helper.

-------------------------------------------------------------------------------
CONFIGURATION (edit at top of file)
-------------------------------------------------------------------------------
- ELEMENTS: list of supported elements (default: ["Mo","Nb","Ta","V","W"])
- MODEL_TYPE: default model type to use ('xgb' or 'nn')
- USE_PER_ELEMENT: prefer per-element CXTA models where available
- ELEMENTS_FOR_SINGLE: which elements to run single-point classification on
- PARAM_SETS_FOR_SINGLE: list of dicts with parameter sets for single-point predictions
- ELEMENTS_FOR_SWEEP: elements (and "overall") for parameter sweeps
- L0_B_RANGE, L0_A_RANGE: (min, max+1, step) tuples for sweep axes
- FIXED_L1_B, FIXED_L2_B: values held fixed during sweeps
- PLOT_MAP_PATH_TEMPLATE: template for saved existence-domain images

-------------------------------------------------------------------------------
ALGORITHM / DECISION RULE
-------------------------------------------------------------------------------
1. Predict T_copt using the global COPT surrogate (features: L0_b, L1_b, L2_b).
2. Predict T_beta using:
   - Per-element CXTA surrogate (if available and enabled) using (L0_b, L1_b, L2_b, L0_a)
   - Otherwise use global CXTA surrogate with element one-hot encoded.
3. Classify topology:
   - MO if T_copt > T_beta
   - SI otherwise
4. For "overall" sweep: evaluate for all elements and take majority vote at each grid point.

-------------------------------------------------------------------------------
OUTPUTS (files & plots)
-------------------------------------------------------------------------------
When running sweeps or single-point runs the script saves:

- Existence domain maps (PNG) per element / overall:
    results/<element>_existence_domain.png
  (Contour map with SI regions and MO regions, with axes L0_α and L0_β.)

- Console logs describing each evaluated point:
    INFO messages showing predicted T_copt, T_beta and computed topology.

- (If you add saving behavior) You may choose to store numeric maps (numpy arrays)
  or CSV summaries of classification counts per element.

Interpreting the map:
  - Red (MO) indicates parameter combinations where the model predicts a miscibility
    gap intersecting the α–β boundary (T_copt > T_beta).
  - Blue (SI) indicates simple isomorphous behavior (no intersection).

-------------------------------------------------------------------------------
ERROR HANDLING & NOTES
-------------------------------------------------------------------------------
- The script expects processed data pickles to include a `scaler` (StandardScaler)
  and, for global CXTA, an `encoder` (OneHotEncoder) for element encoding. If these
  are missing, the script raises informative errors.
- `find_model_path()` raises FileNotFoundError if model not found — catch this if
  running programmatically and provide fallbacks.
- Sweeps can be expensive (nested loops across grid). Consider:
    • coarser step size for quick checks,
    • vectorizing predictions if memory permits,
    • parallelizing per-element loops externally.
- Predictions use `model.predict()` and assume outputs are scalar per sample.
- Ensure shapes/order of features in processed pickles match model training order.

-------------------------------------------------------------------------------
USAGE EXAMPLES
-------------------------------------------------------------------------------
Run default sweep and save maps:
    $ python topology_classifier.py

Run single-point classification manually (in Python REPL):
    >>> from topology_classifier import predict_t_copt, predict_t_beta, classify_topology
    >>> params = {"l0_b": 10000.0, "l1_b": 0.0, "l2_b": 0.0, "l0_a": 10000.0}
    >>> tcopt = predict_t_copt(params)
    >>> tbeta = predict_t_beta(params, element="Mo")
    >>> classify_topology(tcopt, tbeta)
    'MO'  # or 'SI'

Generate a focused sweep (custom ranges and element):
    - Edit L0_B_RANGE and L0_A_RANGE at top of file, or modularize the sweep function and call from CLI.

-------------------------------------------------------------------------------
DEPENDENCIES
-------------------------------------------------------------------------------
- Python 3.8+
- numpy, pandas, matplotlib
- scikit-learn (for StandardScaler, OneHotEncoder)
- xgboost (for XGBoost models)
- tensorflow (for Keras models; optional if only XGB used)

-------------------------------------------------------------------------------
AUTHOR / MAINTENANCE
-------------------------------------------------------------------------------
Author : Vikas Jindal (IIT BHU)
Last Revised : 2025-10-29

"""


import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union

import xgboost as xgb
try:  # TensorFlow is optional (only needed for the neural-network baseline)
    from tensorflow.keras.models import load_model as keras_load_model
except ImportError:
    keras_load_model = None
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from utils import load_pickle, ensure_dir

# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- Paths ---
# All paths are relative to the directory that contains this script so the
# project can be moved or run from any working directory.
_HERE = Path(__file__).resolve().parent.parent
EXPERIMENTAL_DATA_DIR = _HERE / "data" / "experimental"
VALIDATION_INPUT_CSV  = str(EXPERIMENTAL_DATA_DIR / "validation_input_ml.csv")
VALIDATION_OUTPUT_CSV = str(EXPERIMENTAL_DATA_DIR / "validation_results_corrected.csv")

# --- Constants / Defaults ---
PROCESSED_DIR = "models"
COPT_MODEL_DIR = os.path.join(PROCESSED_DIR, "copt_models")
CXTA_MODEL_DIR = os.path.join(PROCESSED_DIR, "cxta_models")
PER_ELEMENT_DIR = os.path.join(PROCESSED_DIR, "per_element")
PER_ELEMENT_MODEL_DIR = os.path.join(PER_ELEMENT_DIR, "models")

ELEMENTS = ["Mo", "Nb", "Ta", "V", "W"]  # Supported elements

DEFAULT_MODEL_TYPE = "xgb"  # 'xgb' or 'nn'
DEFAULT_SCALE_METHOD = "standard"  # From preprocessing

# --- CONFIGURATION SECTION ---
# Edit these variables to configure the script.
# All possible calculations are included by default (loops over elements, multiple param sets).
# Comment out lines or modify lists/dicts to skip/customize.

# General options (applied to all calculations)
MODEL_TYPE = "xgb"  # 'xgb' or 'nn'
USE_PER_ELEMENT = True  # Prefer per-element CXTA model if available; set to False to force global

# Single-point classification options
# Runs for all listed elements and parameter sets by default.
# Comment out elements or param dicts to skip specific ones.
ELEMENTS_FOR_SINGLE = ELEMENTS  # All elements by default; e.g., ["Mo", "Nb"] to limit
PARAM_SETS_FOR_SINGLE = [
    # {"l0_b": 10000.0, "l1_b": 5000.0, "l2_b": 1000.0, "l0_a": 20000.0},  # Example set 1
    {"l0_b": 10000.0, "l1_b": 0.0, "l2_b": 0.0, "l0_a": 10000.0},        # Example set 2
    {"l0_b": 20000.0, "l1_b": 0.0, "l2_b": 0.0, "l0_a": 10000.0},        # Example set 2
    {"l0_b": 30000.0, "l1_b": 0.0, "l2_b": 0.0, "l0_a": 10000.0},        # Example set 2
    {"l0_b": 40000.0, "l1_b": 0.0, "l2_b": 0.0, "l0_a": 10000.0},        # Example set 2
    {"l0_b": 50000.0, "l1_b": 0.0, "l2_b": 0.0, "l0_a": 10000.0},        # Example set 2
    # Add more dicts for additional param combinations
]

# Sweep (existence domain map) options
# Runs sweeps for all listed elements by default, including "overall" for combined map.
# Comment out elements or modify ranges/fixed values to skip/customize.
ELEMENTS_FOR_SWEEP = ELEMENTS + ["overall"]  # All elements + overall by default; e.g., ["Mo", "overall"] to limit
L0_B_RANGE = (000, 50001, 2500)  # (min, max+1, step) for L0_b
L0_A_RANGE = (000, 50001, 2500)  # (min, max+1, step) for L0_a
FIXED_L1_B = 0.0
FIXED_L2_B = 0.0
PLOT_MAP_PATH_TEMPLATE = "results/{element}_existence_domain.png"
PLOT_3CLASS_PATH_TEMPLATE = "results/{element}_existence_domain_3class.png"

# GP model directory mirrors the XGB layout (gp_copt_tc.pkl, gp_cxta_<elem>_tc.pkl)
GP_COPT_MODEL_DIR = COPT_MODEL_DIR
GP_CXTA_MODEL_DIR = CXTA_MODEL_DIR
GP_PER_ELEMENT_MODEL_DIR = PER_ELEMENT_MODEL_DIR

# --- Helper Functions ---
def load_model(model_path: str):
    """Load XGBoost or Keras model."""
    if model_path.endswith(".pkl"):
        return load_pickle(model_path)
    elif model_path.endswith(".keras") or model_path.endswith(".h5"):
        return keras_load_model(model_path)
    else:
        raise ValueError(f"Unsupported model file: {model_path}")


def find_model_path(base_dir: str, name_pattern: str, model_type: str = MODEL_TYPE) -> str:
    """Find model file by pattern (e.g., 'xgb_copt_tc.pkl')."""
    candidates = [
        f"{model_type}_{name_pattern}.pkl" if model_type == "xgb" else f"{model_type}_{name_pattern}.keras",
        f"{model_type}_{name_pattern}_tc.pkl" if model_type == "xgb" else f"{model_type}_{name_pattern}_tc.keras",
    ]
    for cand in candidates:
        path = os.path.join(base_dir, cand)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No model found for pattern '{name_pattern}' in {base_dir}")


def get_scaler_from_data(data: Dict) -> StandardScaler:
    """Extract scaler from processed data (assumes StandardScaler)."""
    if "scaler" not in data:
        raise KeyError("No scaler found in processed data.")
    return data["scaler"]


def get_encoder_from_data(data: Dict) -> Optional[OneHotEncoder]:
    """Extract OneHotEncoder if present (for global CXTA)."""
    return data.get("encoder", None)


def prepare_input(features: np.ndarray, scaler: StandardScaler, encoder: Optional[OneHotEncoder] = None,
                  element: Optional[str] = None) -> np.ndarray:
    """Scale features and append encoded element if encoder present."""
    scaled = scaler.transform(features)
    if encoder and element:
        elem_df = pd.DataFrame({"element1": [element]})
        encoded = encoder.transform(elem_df)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        scaled = np.hstack([scaled, encoded])
    return scaled


def predict_with_model(model: Union[xgb.XGBRegressor, "keras.Model"], X: np.ndarray) -> np.ndarray:
    """Predict using XGBoost or Keras model."""
    preds = model.predict(X)
    return preds.flatten() if preds.ndim > 1 else preds


# --- Core Prediction Functions ---
def predict_t_copt(params: Dict[str, float], model_type: str = MODEL_TYPE) -> float:
    """
    Predict T_copt using global COPT surrogate.
    :param params: Dict with 'l0_b', 'l1_b', 'l2_b'
    :return: Predicted T_copt
    """
    data_path = os.path.join(PROCESSED_DIR, "copt_global.pkl")
    data = load_pickle(data_path)
    scaler = get_scaler_from_data(data)
    
    features = np.array([[params["l0_b"], params["l1_b"], params["l2_b"]]])
    scaled = prepare_input(features, scaler)
    
    model_path = find_model_path(COPT_MODEL_DIR, "copt_tc", model_type)
    model = load_model(model_path)
    t_copt = predict_with_model(model, scaled)[0]
    logger.info(f"Predicted T_copt: {t_copt:.2f}")
    return t_copt


def predict_t_beta(params: Dict[str, float], element: str, use_per_element: bool = USE_PER_ELEMENT,
                   model_type: str = MODEL_TYPE) -> float:
    """
    Predict T_beta using CXTA surrogate (per-element if available, else global).
    :param params: Dict with 'l0_b', 'l1_b', 'l2_b', 'l0_a'
    :param element: Element name (e.g., 'Mo')
    :param use_per_element: Prefer per-element model if exists
    :return: Predicted T_beta
    """
    if use_per_element:
        data_path = os.path.join(PER_ELEMENT_DIR, f"cxta_{element}_processed.pkl")
        if os.path.exists(data_path):
            data = load_pickle(data_path)
            scaler = get_scaler_from_data(data)
            features = np.array([[params["l0_b"], params["l1_b"], params["l2_b"], params["l0_a"]]])
            scaled = prepare_input(features, scaler)
            model_path = find_model_path(PER_ELEMENT_MODEL_DIR, f"cxta_{element}_tc", model_type)
            model = load_model(model_path)
            t_beta = predict_with_model(model, scaled)[0]
            logger.info(f"Predicted T_beta (per-element {element}): {t_beta:.2f}")
            return t_beta
    
    # Fallback to global
    data_path = os.path.join(PROCESSED_DIR, "cxta_global.pkl")
    data = load_pickle(data_path)
    scaler = get_scaler_from_data(data)
    encoder = get_encoder_from_data(data)
    
    features = np.array([[params["l0_b"], params["l1_b"], params["l2_b"], params["l0_a"]]])
    scaled = prepare_input(features, scaler, encoder, element)
    
    model_path = find_model_path(CXTA_MODEL_DIR, "cxta_global_tc", model_type)
    model = load_model(model_path)
    t_beta = predict_with_model(model, scaled)[0]
    logger.info(f"Predicted T_beta (global for {element}): {t_beta:.2f}")
    return t_beta


def classify_topology(t_copt: float, t_beta: float) -> str:
    """Apply decision rule: MO if T_copt > T_beta, else SI."""
    topology = "MO" if t_copt > t_beta else "SI"
    logger.info(f"Classified topology: {topology} (T_copt={t_copt:.2f}, T_beta={t_beta:.2f})")
    return topology


# --- GP-based uncertainty prediction ---

def predict_t_copt_gp(params: Dict[str, float]) -> Tuple[float, float]:
    """
    Predict T_copt mean and std using the GP surrogate.
    Returns (mean, std).
    """
    data_path = os.path.join(PROCESSED_DIR, "copt_global.pkl")
    data = load_pickle(data_path)
    scaler = get_scaler_from_data(data)
    features = np.array([[params["l0_b"], params["l1_b"], params["l2_b"]]])
    scaled = prepare_input(features, scaler)
    model_path = os.path.join(GP_COPT_MODEL_DIR, "gp_copt_tc.pkl")
    model = load_model(model_path)
    mean, std = model.predict(scaled, return_std=True)
    return float(mean[0]), float(std[0])


def predict_t_beta_gp(params: Dict[str, float], element: str,
                      use_per_element: bool = USE_PER_ELEMENT) -> Tuple[float, float]:
    """
    Predict T_beta mean and std using the GP surrogate (per-element preferred).
    Returns (mean, std).
    """
    if use_per_element:
        data_path = os.path.join(PER_ELEMENT_DIR, f"cxta_{element}_processed.pkl")
        model_path = os.path.join(GP_PER_ELEMENT_MODEL_DIR, f"gp_cxta_{element}_tc.pkl")
        if os.path.exists(data_path) and os.path.exists(model_path):
            data = load_pickle(data_path)
            scaler = get_scaler_from_data(data)
            features = np.array([[params["l0_b"], params["l1_b"], params["l2_b"], params["l0_a"]]])
            scaled = prepare_input(features, scaler)
            model = load_model(model_path)
            mean, std = model.predict(scaled, return_std=True)
            return float(mean[0]), float(std[0])

    # Fallback to global GP
    data_path = os.path.join(PROCESSED_DIR, "cxta_global.pkl")
    data = load_pickle(data_path)
    scaler = get_scaler_from_data(data)
    encoder = get_encoder_from_data(data)
    features = np.array([[params["l0_b"], params["l1_b"], params["l2_b"], params["l0_a"]]])
    scaled = prepare_input(features, scaler, encoder, element)
    model_path = os.path.join(GP_CXTA_MODEL_DIR, "gp_cxta_global_tc.pkl")
    model = load_model(model_path)
    mean, std = model.predict(scaled, return_std=True)
    return float(mean[0]), float(std[0])


def classify_topology_with_uncertainty(params: Dict[str, float], element: str,
                                       use_per_element: bool = USE_PER_ELEMENT) -> Tuple[str, float, float, float, float]:
    """
    Three-class topology classification using GP uncertainty.

    Decision rule:
      gap  = T_copt_mean - T_beta_mean
      band = 2 * sqrt(sigma_copt^2 + sigma_beta^2)

      UNCERTAIN if |gap| < band
      MO        if gap >= band
      SI        if gap <= -band

    Returns (topology, t_copt_mean, sigma_copt, t_beta_mean, sigma_beta).
    """
    t_copt_mean, sigma_copt = predict_t_copt_gp(params)
    t_beta_mean, sigma_beta = predict_t_beta_gp(params, element, use_per_element)
    gap = t_copt_mean - t_beta_mean
    band = 2.0 * np.sqrt(sigma_copt ** 2 + sigma_beta ** 2)
    if gap >= band:
        topology = "MO"
    elif gap <= -band:
        topology = "SI"
    else:
        topology = "UNCERTAIN"
    return topology, t_copt_mean, sigma_copt, t_beta_mean, sigma_beta


# --- Three-class sweep ---

# Numeric codes for the three-class map: 0=SI, 1=UNCERTAIN, 2=MO
_TOPO3_CODE = {"SI": 0, "UNCERTAIN": 1, "MO": 2}


def classify_sweep_3class(element: str, l0_b_range: Tuple, l0_a_range: Tuple,
                           fixed_l1_b: float, fixed_l2_b: float,
                           use_per_element: bool = USE_PER_ELEMENT) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sweep the (L0_b, L0_a) grid and assign one of SI / UNCERTAIN / MO at each point
    using the GP uncertainty criterion.  For 'overall', each point is classified
    per-element and the majority code is taken (ties broken toward UNCERTAIN).
    Returns (L0_a, L0_b, codes) where codes ∈ {0, 1, 2}.
    """
    l0_a_vals = np.arange(*l0_a_range)
    l0_b_vals = np.arange(*l0_b_range)
    L0_a, L0_b = np.meshgrid(l0_a_vals, l0_b_vals)
    codes = np.zeros_like(L0_a, dtype=int)

    elements_to_eval = ELEMENTS if element == "overall" else [element]

    all_codes: List[np.ndarray] = []
    for elem in elements_to_eval:
        elem_codes = np.zeros_like(L0_a, dtype=int)
        for i in range(L0_a.shape[0]):
            for j in range(L0_a.shape[1]):
                params = {
                    "l0_b": float(L0_b[i, j]),
                    "l1_b": fixed_l1_b,
                    "l2_b": fixed_l2_b,
                    "l0_a": float(L0_a[i, j]),
                }
                topo, *_ = classify_topology_with_uncertainty(params, elem, use_per_element)
                elem_codes[i, j] = _TOPO3_CODE[topo]
        all_codes.append(elem_codes)

    if element == "overall":
        # Majority vote across elements; ties -> UNCERTAIN (1)
        stacked = np.stack(all_codes, axis=0)  # (n_elem, rows, cols)
        for code_val, label in [(2, "MO"), (0, "SI"), (1, "UNCERTAIN")]:
            # Apply in order: clear majority wins; UNCERTAIN wins ties
            pass
        # Use simple median rounded; median of {0,1,2} naturally centres on UNCERTAIN for ties
        codes = np.round(np.median(stacked, axis=0)).astype(int)
    else:
        codes = all_codes[0]

    return L0_a, L0_b, codes


def plot_existence_domain_3class(l0_a: np.ndarray, l0_b: np.ndarray, codes: np.ndarray,
                                  element: str, output_path: str) -> Dict[str, float]:
    """
    Plot three-region existence domain map.
    SI = blue, MO = orange, UNCERTAIN = gray hatched.
    Returns fraction dict {'SI': f, 'UNCERTAIN': f, 'MO': f}.
    """
    total = codes.size
    frac_si   = float((codes == 0).sum()) / total
    frac_unc  = float((codes == 1).sum()) / total
    frac_mo   = float((codes == 2).sum()) / total

    fig, ax = plt.subplots(figsize=(8, 6))

    # Filled regions
    ax.contourf(l0_a, l0_b, codes, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=["#4878CF", "#cccccc", "#f28e2b"], alpha=0.7)

    # Gray hatch overlay for UNCERTAIN band
    unc_mask = np.where(codes == 1, 1.0, np.nan)
    ax.contourf(l0_a, l0_b, unc_mask, levels=[0.5, 1.5],
                colors="none", hatches=["////"])

    # Boundary contour between SI and UNCERTAIN, and UNCERTAIN and MO
    ax.contour(l0_a, l0_b, codes, levels=[0.5, 1.5], colors="black", linewidths=0.8, linestyles="--")

    legend_handles = [
        mpatches.Patch(facecolor="#4878CF", alpha=0.7, label=f"SI ({frac_si:.1%})"),
        mpatches.Patch(facecolor="#cccccc", alpha=0.7, hatch="////",
                       label=f"UNCERTAIN ({frac_unc:.1%})"),
        mpatches.Patch(facecolor="#f28e2b", alpha=0.7, label=f"MO ({frac_mo:.1%})"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

    ax.set_xlabel("L0_α (J/mol)")
    ax.set_ylabel("L0_β (J/mol)")
    title = (f"Existence Domain — {element}-Ti (3-class GP)"
             if element != "overall"
             else "Overall Existence Domain — 3-class GP (majority vote)")
    ax.set_title(title)
    ax.grid(True, linewidth=0.4)

    ensure_dir(os.path.dirname(output_path))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved 3-class existence domain map: {output_path}")

    return {"SI": frac_si, "UNCERTAIN": frac_unc, "MO": frac_mo}


def normalize_topology_label(label: str) -> str:
    label = label.strip().lower()
    if label.startswith("mono"):
        return "MO"
    if label.startswith("simple"):
        return "SI"
    raise ValueError(f"Unknown topology label: {label}")
    
def run_experimental_validation(
    validation_csv: str = VALIDATION_INPUT_CSV,
    use_per_element: bool = USE_PER_ELEMENT,
    model_type: str = MODEL_TYPE,
    output_csv: str = str(EXPERIMENTAL_DATA_DIR / "validation_results_with_predictions.csv"),
):
    """
    Run topology prediction on experimental validation dataset
    and compare with reported topology.
    """
    df = pd.read_csv(validation_csv)

    required_cols = {"element", "l0_b", "l1_b", "l2_b", "l0_a", "reported_topology"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    results = []

    logger.info(f"Running experimental validation on {len(df)} data points")

    for idx, row in df.iterrows():
        params = {
            "l0_b": row["l0_b"],
            "l1_b": row["l1_b"],
            "l2_b": row["l2_b"],
            "l0_a": row["l0_a"],
        }
        element = row["element"]

        try:
            t_copt = predict_t_copt(params, model_type)
            t_beta = predict_t_beta(params, element, use_per_element, model_type)
            pred_topology = classify_topology(t_copt, t_beta)
        except Exception as e:
            logger.error(f"Prediction failed for row {idx}: {e}")
            pred_topology = "FAILED"
            t_copt, t_beta = np.nan, np.nan

        try:
            reported_norm = normalize_topology_label(str(row["reported_topology"]))
        except ValueError:
            reported_norm = None

        correct = (pred_topology == reported_norm) if (pred_topology != "FAILED" and reported_norm is not None) else None

        results.append({
            **row.to_dict(),
            "T_copt_pred": t_copt,
            "T_beta_pred": t_beta,
            "predicted_topology": pred_topology,
            "reported_topology_norm": reported_norm,
            "correct": correct,
        })

    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)

    logger.info(f"Validation results saved to: {output_csv}")

    # --- Summary ---
    # Only rows where both prediction succeeded and a valid reported label exists
    valid = out_df[(out_df["predicted_topology"] != "FAILED") & (out_df["reported_topology_norm"].notna())]
    accuracy = valid["correct"].mean()

    logger.info(f"Validation accuracy: {accuracy:.3f} ({valid['correct'].sum():.0f}/{len(valid)} evaluable rows)")
    print("\n=== CONFUSION MATRIX ===")
    print(pd.crosstab(
        valid["reported_topology_norm"],
        valid["predicted_topology"],
        rownames=["Reported"],
        colnames=["Predicted"]
    ))

    return out_df


# --- Sweep and Mapping Functions ---
def generate_sweep(l0_b_range: Tuple[float, float, float], l0_a_range: Tuple[float, float, float],
                   fixed_l1_b: float = FIXED_L1_B, fixed_l2_b: float = FIXED_L2_B) -> Tuple:
    """Generate meshgrid for L0_a vs L0_b sweep (swapped axes)."""
    l0_a_vals = np.arange(*l0_a_range)
    l0_b_vals = np.arange(*l0_b_range)
    L0_a, L0_b = np.meshgrid(l0_a_vals, l0_b_vals)  # L0_a on x, L0_b on y
    return L0_a, L0_b, fixed_l1_b, fixed_l2_b


def classify_sweep(element: str, l0_b_range: Tuple, l0_a_range: Tuple, fixed_l1_b: float, fixed_l2_b: float,
                   model_type: str = MODEL_TYPE, use_per_element: bool = USE_PER_ELEMENT) -> Tuple:
    """Classify topologies over a parameter sweep."""
    L0_a, L0_b, _, _ = generate_sweep(l0_b_range, l0_a_range, fixed_l1_b, fixed_l2_b)
    topologies = np.zeros_like(L0_a, dtype=int)  # 0: SI, 1: MO
    
    if element == "overall":
        # For overall, compute for all elements and take majority vote
        topologies_list = []
        for elem in ELEMENTS:
            elem_topologies = np.zeros_like(L0_a, dtype=int)
            for i in range(L0_a.shape[0]):
                for j in range(L0_a.shape[1]):
                    params = {
                        "l0_b": L0_b[i, j],
                        "l1_b": fixed_l1_b,
                        "l2_b": fixed_l2_b,
                        "l0_a": L0_a[i, j]
                    }
                    t_copt = predict_t_copt(params, model_type)
                    t_beta = predict_t_beta(params, elem, use_per_element, model_type)
                    elem_topologies[i, j] = 1 if t_copt > t_beta else 0
            topologies_list.append(elem_topologies)
        # Majority vote: MO if >= half the elements are MO
        topologies = (np.mean(topologies_list, axis=0) >= 0.5).astype(int)
    else:
        # For single element
        for i in range(L0_a.shape[0]):
            for j in range(L0_a.shape[1]):
                params = {
                    "l0_b": L0_b[i, j],
                    "l1_b": fixed_l1_b,
                    "l2_b": fixed_l2_b,
                    "l0_a": L0_a[i, j]
                }
                t_copt = predict_t_copt(params, model_type)
                t_beta = predict_t_beta(params, element, use_per_element, model_type)
                topologies[i, j] = 1 if t_copt > t_beta else 0
    
    return L0_a, L0_b, topologies


def plot_existence_domain(l0_a: np.ndarray, l0_b: np.ndarray, topologies: np.ndarray,
                          element: str, output_path: str):
    """Plot 2D contour map of SI/MO regions (swapped axes: x=L0_α, y=L0_β)."""
    plt.figure(figsize=(8, 6))
    plt.contourf(l0_a, l0_b, topologies, levels=[-0.5, 0.5, 1.5], colors=["blue", "red"], alpha=0.5)
    plt.colorbar(ticks=[0, 1], format=plt.FuncFormatter(lambda x, _: "SI" if x == 0 else "MO"))
    plt.xlabel("L0_α (J/mol)")
    plt.ylabel("L0_β (J/mol)")
    title = f"Existence Domain Map for {element}-Ti" if element != "overall" else "Overall Existence Domain Map (Majority across Elements)"
    plt.title(title)
    plt.grid(True)
    ensure_dir(os.path.dirname(output_path))
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Saved existence domain map: {output_path}")


# --- Main Execution ---
def main():
    # Single-point classification for all configured elements and param sets
    logger.info("Running single-point classifications...")
    for element in ELEMENTS_FOR_SINGLE:
        if element not in ELEMENTS:
            logger.warning(f"Skipping invalid element: {element}")
            continue
        for idx, params in enumerate(PARAM_SETS_FOR_SINGLE, 1):
            logger.info(f"Processing {element} - Param Set {idx}")
            t_copt = predict_t_copt(params)
            t_beta = predict_t_beta(params, element)
            topology = classify_topology(t_copt, t_beta)
            print(f"{element} - Param Set {idx}: Topology = {topology}")

    # Sweep for existence domain maps for all configured elements
    logger.info("Running parameter sweeps for existence domain maps...")
    for element in ELEMENTS_FOR_SWEEP:
        if element != "overall" and element not in ELEMENTS:
            logger.warning(f"Skipping invalid sweep element: {element}")
            continue
        plot_path = PLOT_MAP_PATH_TEMPLATE.format(element=element.lower())
        l0_a, l0_b, topologies = classify_sweep(
            element, L0_B_RANGE, L0_A_RANGE, FIXED_L1_B, FIXED_L2_B
        )
        plot_existence_domain(l0_a, l0_b, topologies, element, plot_path)

    # --- Experimental validation ---
    logger.info("Running experimental topology validation...")
    run_experimental_validation(
        validation_csv=VALIDATION_INPUT_CSV,
        use_per_element=True,
        model_type="xgb",
        output_csv=VALIDATION_OUTPUT_CSV,
    )

    # --- 3-class GP existence domain maps ---
    logger.info("Running 3-class GP existence domain sweeps...")
    fractions: Dict[str, Dict[str, float]] = {}
    for element in ELEMENTS_FOR_SWEEP:
        if element != "overall" and element not in ELEMENTS:
            logger.warning(f"Skipping invalid sweep element: {element}")
            continue
        plot_path = PLOT_3CLASS_PATH_TEMPLATE.format(element=element.lower())
        logger.info(f"  Sweeping {element}...")
        l0_a, l0_b, codes = classify_sweep_3class(
            element, L0_B_RANGE, L0_A_RANGE, FIXED_L1_B, FIXED_L2_B
        )
        frac = plot_existence_domain_3class(l0_a, l0_b, codes, element, plot_path)
        fractions[element] = frac

    print("\n=== 3-CLASS EXISTENCE DOMAIN FRACTIONS ===")
    print(f"{'System':<12} {'SI':>8} {'UNCERTAIN':>12} {'MO':>8}")
    print("-" * 44)
    for elem, frac in fractions.items():
        label = f"{elem}-Ti" if elem != "overall" else "overall"
        print(f"{label:<12} {frac['SI']:>7.1%}  {frac['UNCERTAIN']:>10.1%}  {frac['MO']:>7.1%}")


if __name__ == "__main__":
    main()