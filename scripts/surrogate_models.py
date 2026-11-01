#!/usr/bin/env python3

"""
surrogate_models.py

This module automates the training, evaluation, and saving of surrogate machine-learning
models (XGBoost and Neural Networks) for predicting thermodynamic or materials-related
quantities such as T_copt and T_beta.

Key features:
--------------
1. **Model Types Supported**
   - Gradient-boosted regression trees using XGBoost.
   - Fully-connected feed-forward neural networks using TensorFlow/Keras.

2. **Data Handling**
   - Automatically loads preprocessed datasets stored as pickled dictionaries:
       processed/copt_global.pkl
       processed/cxta_global.pkl
       processed/per_element/cxta_<element>_processed.pkl
     Each dataset must contain:
       X_train, y_train, X_val, y_val

3. **Model Training and Saving**
   - Performs hyperparameter tuning (via GridSearchCV) for XGBoost.
   - Trains neural networks with early stopping for generalization.
   - Saves trained models and their performance metrics (R², RMSE, MAE) in structured folders:
       processed/copt_models/
       processed/cxta_models/
       processed/per_element/models/

4. **Output Structure**
   - Example file paths:
       processed/copt_models/xgb_copt_tc.pkl
       processed/copt_models/nn_copt_tc.keras
       processed/cxta_models/xgb_cxta_global_tc.pkl
       processed/per_element/models/xgb_cxta_Mo_tc.pkl
       processed/per_element/models/nn_cxta_Mo_tc.keras
   - Each model is accompanied by a corresponding metrics file:
       <model_filename>_metrics.pkl

5. **Logging and Robustness**
   - Logs all training steps and warnings.
   - Gracefully skips missing datasets.
   - Ensures all directories are created before saving models.

Usage:
------
    $ python surrogate_models.py

This will:
    - Train global and per-element surrogate models (if input data exist),
    - Save trained models and validation metrics,
    - Provide structured output ready for downstream analysis or deployment.

Author: [Your Name]
Last Updated: [Date]
"""

import os
import pickle
import logging
import xgboost as xgb
import numpy as np
try:  # TensorFlow is optional: only the neural-network baseline needs it.
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    HAVE_TF = True
except ImportError:
    HAVE_TF = False
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import ensure_dir

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- XGBoost Surrogate ---
class XGBoostSurrogate:
    def __init__(self, objective='reg:squarederror'):
        self.objective = objective
        self.model = None
        self.best_params = None

    def tune_hyperparams(self, X_train, y_train, param_grid=None, cv=5):
        if param_grid is None:
            param_grid = {'n_estimators': [100, 200], 'max_depth': [3, 4], 'learning_rate': [0.01, 0.1]}
        self.model = xgb.XGBRegressor(objective=self.objective, random_state=42)
        grid = GridSearchCV(self.model, param_grid, cv=cv, scoring='r2', n_jobs=-1)
        grid.fit(X_train, y_train)
        self.best_params = grid.best_params_
        self.model = grid.best_estimator_
        logger.info(f"Best XGB params: {self.best_params}, CV R²={grid.best_score_:.3f}")
        return self

    def train(self, X_train, y_train, params=None):
        if params is None:
            params = self.best_params or {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1}
        self.model = xgb.XGBRegressor(**params, objective=self.objective, random_state=42)
        self.model.fit(X_train, y_train)
        logger.info("XGBoost trained.")
        return self

    def predict(self, X):
        return self.model.predict(X)

    def save_model(self, filepath):
        ensure_dir(os.path.dirname(filepath))
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        logger.info(f"XGB model saved to {filepath}")


# --- XGBoost Quantile Surrogate (native uncertainty) ---
class XGBoostQuantileSurrogate:
    """
    Gradient-boosted quantile regression for native predictive intervals.

    Fits one model per quantile (default 0.05 / 0.50 / 0.95) using XGBoost's
    `reg:quantileerror` objective, giving a prediction interval from the tree
    surrogate itself without the stationary-kernel assumption of the GP.

    Intended as an XGBoost-native alternative to the GPR predictive standard
    deviation used for the three-class topology band (see utils.build_3class_codes).
    Requires xgboost >= 2.0.
    """

    def __init__(self, quantiles=(0.05, 0.50, 0.95)):
        self.quantiles = tuple(quantiles)
        self.models = {}
        self.params = None

    def train(self, X_train, y_train, params=None):
        if params is None:
            params = {'n_estimators': 200, 'max_depth': 4, 'learning_rate': 0.1}
        self.params = params
        for q in self.quantiles:
            m = xgb.XGBRegressor(
                objective='reg:quantileerror',
                quantile_alpha=q,
                random_state=42,
                **params,
            )
            m.fit(X_train, y_train)
            self.models[q] = m
        logger.info(f"XGB quantile models trained for q={self.quantiles}")
        return self

    def predict(self, X):
        """Return (lower, median, upper) arrays for the configured quantiles."""
        qs = sorted(self.quantiles)
        return tuple(self.models[q].predict(X) for q in qs)

    def predict_mean_std(self, X):
        """
        Return (mean, std) with mean = median quantile and std approximated from
        the central interval width, assuming an approximately Gaussian interval:
            std ~ (upper - lower) / (2 * z)
        where z is the standard normal quantile for the outer level.
        Provided so quantile output can be substituted directly into the existing
        three-class band machinery.
        """
        from scipy.stats import norm
        qs = sorted(self.quantiles)
        lo, mid, hi = (self.models[q].predict(X) for q in qs)
        z = norm.ppf(qs[-1])
        std = (hi - lo) / (2.0 * z)
        return mid, np.maximum(std, 0.0)

    def save_model(self, filepath):
        ensure_dir(os.path.dirname(filepath))
        with open(filepath, 'wb') as f:
            pickle.dump({'quantiles': self.quantiles,
                         'models': self.models,
                         'params': self.params}, f)
        logger.info(f"XGB quantile models saved to {filepath}")


# --- Neural Net Surrogate ---
class NeuralNetSurrogate:
    def __init__(self, input_dim, layers=None, dropout_rate=0.2):
        if layers is None:
            layers = [64, 32]
        self.input_dim = input_dim
        self.layers = layers
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None

    def build_model(self, learning_rate=0.001):
        if not HAVE_TF:
            return self
        inputs = Input(shape=(self.input_dim,))
        x = Dense(self.layers[0], activation='relu')(inputs)
        x = Dropout(self.dropout_rate)(x)
        for l in self.layers[1:]:
            x = Dense(l, activation='relu')(x)
            x = Dropout(self.dropout_rate)(x)
        outputs = Dense(1, activation='linear')(x)
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse', metrics=['mae'])
        return self

    def train(self, X_train, y_train, X_val, y_val, epochs=200, batch_size=32):
        if not HAVE_TF:
            logger.info('TensorFlow not installed: skipping neural-network baseline.')
            return self
        es = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
        self.history = self.model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=1
        )
        final_val_loss = self.history.history['val_loss'][-1] if self.history.history.get('val_loss') else None
        logger.info(f"NN trained. Final val_loss={final_val_loss:.3f}" if final_val_loss is not None else "NN trained.")
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError('neural network not trained')
        preds = self.model.predict(X)
        return np.asarray(preds).reshape(-1)

    def save_model(self, filepath):
        if self.model is None:
            return
        ensure_dir(os.path.dirname(filepath))
        # Keras save: can save to a single .keras file (TF SavedModel dir or HDF5 depending on path)
        try:
            # If extension is .keras or no extension, use model.save
            self.model.save(filepath)
            logger.info(f"NN model saved to {filepath}")
        except Exception as e:
            # Fallback: save weights + architecture pickle (less ideal)
            logger.warning(f"Keras model.save failed ({e}); falling back to pickle of model.to_json()+weights.")
            try:
                arch = self.model.to_json()
                weights_path = filepath + ".weights.h5"
                self.model.save_weights(weights_path)
                with open(filepath + ".arch.json", "w") as f:
                    f.write(arch)
                logger.info(f"Saved NN arch+weights to {filepath}.arch.json and {weights_path}")
            except Exception as e2:
                logger.error(f"Failed to fallback-save NN model: {e2}")


# --- Main Training Routine ---
def _compute_and_save_metrics(y_true, y_pred, model_path):
    try:
        r2 = float(r2_score(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        metrics = {"R2": r2, "RMSE": rmse, "MAE": mae}
        metrics_file = os.path.splitext(model_path)[0] + "_metrics.pkl"
        with open(metrics_file, "wb") as f:
            pickle.dump(metrics, f)
        logger.info(f"Saved metrics to {metrics_file}")
        return metrics
    except Exception as e:
        logger.warning(f"Failed to compute/save metrics for {model_path}: {e}")
        return None


def train_all_models():
    processed_dir = "models"
    per_element_dir = os.path.join(processed_dir, "per_element")
    copt_model_dir = os.path.join(processed_dir, "copt_models")
    cxta_model_dir = os.path.join(processed_dir, "cxta_models")
    per_element_model_dir = os.path.join(per_element_dir, "models")

    ensure_dir(copt_model_dir)
    ensure_dir(cxta_model_dir)
    ensure_dir(per_element_model_dir)

    # --- COPT Global ---
    try:
        with open(os.path.join(processed_dir, "copt_global.pkl"), 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        logger.warning("COPT global data file missing. Skipping COPT global.")
        data = None
    if data:
        X_train, y_train, X_val, y_val = data['X_train'], data['y_train'], data['X_val'], data['y_val']
        # XGBoost: tune and use grid result
        xgb_copt = XGBoostSurrogate().tune_hyperparams(X_train, y_train)
        xgb_model_path = os.path.join(copt_model_dir, "xgb_copt_tc.pkl")
        xgb_copt.save_model(xgb_model_path)
        # Save metrics for the tuned model (use validation set if available)
        try:
            y_val_pred = xgb_copt.predict(X_val)
            _compute_and_save_metrics(y_val, y_val_pred, xgb_model_path)
        except Exception:
            pass

        # NN
        nn_copt = NeuralNetSurrogate(input_dim=X_train.shape[1]).build_model()
        nn_copt.train(X_train, y_train, X_val, y_val)
        nn_model_path = os.path.join(copt_model_dir, "nn_copt_tc.keras")
        nn_copt.save_model(nn_model_path)
        try:
            y_val_pred = nn_copt.predict(X_val)
            _compute_and_save_metrics(y_val, y_val_pred, nn_model_path)
        except Exception:
            pass

    # --- CXTA Global ---
    try:
        with open(os.path.join(processed_dir, "cxta_global.pkl"), 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        logger.warning("CXTA global data file missing. Skipping CXTA global.")
        data = None
    if data:
        X_train, y_train, X_val, y_val = data['X_train'], data['y_train'], data['X_val'], data['y_val']
        xgb_cxta = XGBoostSurrogate().tune_hyperparams(X_train, y_train)
        xgb_cxta_path = os.path.join(cxta_model_dir, "xgb_cxta_global_tc.pkl")
        xgb_cxta.save_model(xgb_cxta_path)
        try:
            y_val_pred = xgb_cxta.predict(X_val)
            _compute_and_save_metrics(y_val, y_val_pred, xgb_cxta_path)
        except Exception:
            pass

        nn_cxta = NeuralNetSurrogate(input_dim=X_train.shape[1]).build_model()
        nn_cxta.train(X_train, y_train, X_val, y_val)
        nn_cxta_path = os.path.join(cxta_model_dir, "nn_cxta_global_tc.keras")
        nn_cxta.save_model(nn_cxta_path)
        try:
            y_val_pred = nn_cxta.predict(X_val)
            _compute_and_save_metrics(y_val, y_val_pred, nn_cxta_path)
        except Exception:
            pass

    # --- CXTA Per-element ---
    if os.path.exists(per_element_dir):
        for file in os.listdir(per_element_dir):
            file_path = os.path.join(per_element_dir, file)
            if os.path.isfile(file_path) and file.endswith("_processed.pkl"):
                # element is after 'cxta_' prefix if present
                element = file.split("_")[1] if file.startswith("cxta_") else file.split("_")[0]
                try:
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)
                except Exception as e:
                    logger.warning(f"Failed to load {file}: {e}")
                    continue
                X_train, y_train, X_val, y_val = data['X_train'], data['y_train'], data['X_val'], data['y_val']
                # XGB
                xgb_model = XGBoostSurrogate().tune_hyperparams(X_train, y_train)
                xgb_model_path = os.path.join(per_element_model_dir, f"xgb_cxta_{element}_tc.pkl")
                xgb_model.save_model(xgb_model_path)
                try:
                    y_val_pred = xgb_model.predict(X_val)
                    _compute_and_save_metrics(y_val, y_val_pred, xgb_model_path)
                except Exception:
                    pass

                # NN
                nn_model = NeuralNetSurrogate(input_dim=X_train.shape[1]).build_model()
                nn_model.train(X_train, y_train, X_val, y_val)
                nn_model_path = os.path.join(per_element_model_dir, f"nn_cxta_{element}_tc.keras")
                nn_model.save_model(nn_model_path)
                try:
                    y_val_pred = nn_model.predict(X_val)
                    _compute_and_save_metrics(y_val, y_val_pred, nn_model_path)
                except Exception:
                    pass


def train_quantile_models():
    """
    Train XGBoost quantile surrogates for COPT (global) and CXTA (per element),
    alongside the existing point-estimate models. Saves to the same directories
    with an `xgbq_` prefix so nothing existing is overwritten:

        models/copt_models/xgbq_copt_tc.pkl
        models/per_element/models/xgbq_cxta_<element>_tc.pkl

    Run with:  python surrogate_models.py --quantile
    """
    processed_dir = "models"
    per_element_dir = os.path.join(processed_dir, "per_element")
    copt_model_dir = os.path.join(processed_dir, "copt_models")
    per_element_model_dir = os.path.join(per_element_dir, "models")
    ensure_dir(copt_model_dir)
    ensure_dir(per_element_model_dir)

    # --- COPT global ---
    copt_path = os.path.join(processed_dir, "copt_global.pkl")
    if os.path.exists(copt_path):
        with open(copt_path, "rb") as f:
            data = pickle.load(f)
        logger.info("Training quantile surrogate: COPT global")
        qm = XGBoostQuantileSurrogate().train(data["X_train"], data["y_train"])
        qm.save_model(os.path.join(copt_model_dir, "xgbq_copt_tc.pkl"))
        mean, std = qm.predict_mean_std(data["X_val"])
        _compute_and_save_metrics(data["y_val"], mean,
                                  os.path.join(copt_model_dir, "xgbq_copt_tc.pkl"))
        logger.info(f"COPT global: mean sigma on val = {std.mean():.2f} K")
    else:
        logger.warning(f"Missing {copt_path}; skipping COPT quantile models.")

    # --- CXTA per element ---
    if os.path.exists(per_element_dir):
        for file in sorted(os.listdir(per_element_dir)):
            if not (file.startswith("cxta_") and file.endswith("_processed.pkl")):
                continue
            element = file[len("cxta_"):-len("_processed.pkl")]
            with open(os.path.join(per_element_dir, file), "rb") as f:
                data = pickle.load(f)
            logger.info(f"Training quantile surrogate: CXTA Ti-{element}")
            qm = XGBoostQuantileSurrogate().train(data["X_train"], data["y_train"])
            out = os.path.join(per_element_model_dir, f"xgbq_cxta_{element}_tc.pkl")
            qm.save_model(out)
            mean, std = qm.predict_mean_std(data["X_val"])
            _compute_and_save_metrics(data["y_val"], mean, out)
            logger.info(f"Ti-{element}: mean sigma on val = {std.mean():.2f} K")
    else:
        logger.warning(f"Missing {per_element_dir}; skipping CXTA quantile models.")


if __name__ == "__main__":
    import sys
    if "--quantile" in sys.argv:
        train_quantile_models()
    else:
        train_all_models()
