import os
import pickle
import logging
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from tensorflow.keras.models import load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIRS = {
    "copt": "models/copt_models",
    "cxta": "models/cxta_models",
}

MODEL_LIST = [
    "COPT_xgb", "COPT_nn",
    "CXTA_global_xgb", "CXTA_global_nn",
    "CXTA_Mo_xgb", "CXTA_Mo_nn",
    "CXTA_Nb_xgb", "CXTA_Nb_nn",
    "CXTA_Ta_xgb", "CXTA_Ta_nn",
    "CXTA_V_xgb", "CXTA_V_nn",
    "CXTA_W_xgb", "CXTA_W_nn"
]

def load_model_metrics(fname):
    """Try loading metrics from a pickle or Keras model."""
    try:
        if fname.endswith(".keras"):
            model = load_model(fname)
            return None  # For now, Keras models don't have embedded metrics
        else:
            with open(fname, "rb") as f:
                data = pickle.load(f)
                # Check if data contains metrics dictionary
                if isinstance(data, dict) and "metrics" in data:
                    return data["metrics"]
                else:
                    return None
    except Exception as e:
        logger.warning(f"Could not load metrics from {fname}: {e}")
        return None

def evaluate_model(model_name):
    """Check model file existence and load metrics if possible."""
    base_key = model_name.split("_")[0].lower()
    model_dir = MODEL_DIRS.get(base_key)
    if not model_dir:
        logger.warning(f"Unknown model prefix for {model_name}")
        return None

    # try multiple common filename patterns
    candidates = [
        f"{model_name.lower()}.pkl",
        f"{model_name.lower()}.keras",
        f"{model_name.lower()}_tc.pkl",
        f"{model_name.lower()}_tb.pkl"
    ]

    for fname in candidates:
        path = os.path.join(model_dir, fname)
        if os.path.exists(path):
            metrics = load_model_metrics(path)
            return metrics

    logger.warning(f"{model_name}: Missing or no metrics available")
    return None

def summarize_models():
    summary = {}
    for model_name in MODEL_LIST:
        metrics = evaluate_model(model_name)
        summary[model_name] = metrics
    return summary

def print_analysis(summary):
    logger.info("\n=== MODEL PERFORMANCE SUMMARY ===\n")
    for model_name, metrics in summary.items():
        if metrics:
            r2 = metrics.get("R2", "N/A")
            rmse = metrics.get("RMSE", "N/A")
            mae = metrics.get("MAE", "N/A")
            logger.info(f"{model_name} -> R2: {r2}, RMSE: {rmse}, MAE: {mae}")
        else:
            logger.info(f"{model_name} -> Metrics not available")

    # Optional simple analysis
    logger.info("\n=== ANALYSIS ===")
    global_models = ["COPT_xgb", "COPT_nn", "CXTA_global_xgb", "CXTA_global_nn"]
    xgb_r2 = []
    nn_r2 = []
    for m in global_models:
        if summary[m]:
            if "xgb" in m:
                xgb_r2.append(summary[m].get("R2", 0))
            else:
                nn_r2.append(summary[m].get("R2", 0))
    if xgb_r2:
        avg_xgb_r2 = np.mean(xgb_r2)
        logger.info(f"Average R2 for global XGB models: {avg_xgb_r2:.3f}")
    if nn_r2:
        avg_nn_r2 = np.mean(nn_r2)
        logger.info(f"Average R2 for global NN models: {avg_nn_r2:.3f}")

def main():
    summary = summarize_models()
    print_analysis(summary)

if __name__ == "__main__":
    main()
