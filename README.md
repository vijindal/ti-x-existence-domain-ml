# Thermodynamic Surrogate Modeling of Ti–X Binary Alloys

A complete Python pipeline for generating, processing, and surrogate-modeling thermodynamic phase-stability data for binary titanium alloy systems (Ti–Mo, Ti–Nb, Ti–Ta, Ti–V, Ti–W). Ground-truth data are produced by a Java-based Cluster Variation Method (CVM) engine (expCVM.06); machine-learning surrogates replace those expensive simulations at inference time.

---

## Scientific Context

β-stabilized titanium alloys can exhibit either a **monotectoid (MO)** topology, in which a miscibility gap appears inside the β phase field, or a **simple isomorphous (SI)** topology, in which it does not. The boundary between these two regimes is controlled by the sign of the difference between two characteristic temperatures:

- **T_β^c** (`T_copt`): the β-phase consolute (miscibility-gap) temperature  
- **T_{α-β}** (`T_beta`): the α–β transus temperature

Classification rule:

$$\text{Topology} = \begin{cases} \text{MO (Monotectoid)}, & T_\beta^c > T_{\alpha\text{-}\beta} \\ \text{SI (Simple Isomorphous)}, & T_\beta^c \leq T_{\alpha\text{-}\beta} \end{cases}$$

The interaction parameters controlling these temperatures follow a Redlich–Kister (RK) expansion. This project maps how the four leading RK parameters ($L_0^\beta$, $L_1^\beta$, $L_2^\beta$, $L_0^\alpha$) determine topology, using surrogate models to make that map queryable in microseconds.

---

## Dataset Summary

| Property | Value |
|---|---|
| Elements covered | Mo, Nb, Ta, V, W (Ti–X binaries) |
| Theoretical grid size | 6,720 (1,344 per element) |
| Converged simulations | 5,714 (85.0 %) |
| After anomaly filtering | **5,339 valid samples** |
| Per-element range | 992 (Ti–V) – 1,110 (Ti–Ta) |

**Parameter sweep grid:**

| Parameter | Range (J/mol) | N values |
|---|---|---|
| $L_0^\beta$ | 5,000 – 50,000 | 7 |
| $L_1^\beta$ | 0 – 25,000 | 6 |
| $L_2^\beta$ | 0 – 3,000 | 4 |
| $L_0^\alpha$ | 0 – 50,000 | 8 |

All temperature-dependent RK coefficients are fixed to zero; $L_1^\alpha$ and $L_2^\alpha$ are fixed to zero. This is sufficient for the sign-based topology criterion.

---

## Model Performance (Global Models, Test Set)

| Target | Model | R² | RMSE (K) | MAE (K) |
|---|---|---|---|---|
| $T_\beta^c$ (COPT) | XGBoost | 0.9999 | 8.7 | 4.7 |
| $T_\beta^c$ (COPT) | GPR | 0.9999 | 7.4 | 1.5 |
| $T_{\alpha\text{-}\beta}$ (CXTA) | XGBoost | 0.9936 | 40.7 | 17.8 |
| $T_{\alpha\text{-}\beta}$ (CXTA) | GPR | 0.9807 | 70.6 | 22.8 |

---

## Pipeline — Execution Order

All scripts are in `scripts/`. Run them from the project root (`ed/`).

### Step 1 — Data Generation: `scripts/gen_dataset.py`

Runs a full Cartesian sweep of RK parameters, calling the expCVM.06 Java engine once per combination.

- **Engine**: `expCVM.06` (`debug.Main`), JDK 13, 60 s timeout per run
- **Input**: dynamically generated `inputData-ed.txt` per run
- **Outputs parsed**: `CXTA` line → `T_beta`; `COPT` line → `T_copt`; sentinel 1,500 K = failed run
- **Output file**: `data/parsed_results.csv`

### Step 2 — Preprocessing: `scripts/data_preprocessing_2.py`

Cleans raw CSV output and prepares train/validation/test splits.

1. Rule-based exclusion of timed-out, non-converged, and sentinel-value (1,500 K) runs
2. Isolation Forest anomaly detection (contamination = 0.05, `random_state = 42`):
   - COPT model: features = [$L_0^\beta$, $L_1^\beta$, $L_2^\beta$]
   - CXTA model: features = [$L_0^\beta$, $L_1^\beta$, $L_2^\beta$, $L_0^\alpha$]
   - Samples flagged by either filter are removed
3. `StandardScaler` normalization per feature set
4. Train / validation / test split: **72 % / 13 % / 15 %** (`random_state = 42`)
5. Per-element CXTA splits saved alongside global splits

**Input**: `data/parsed_results.csv`  
**Outputs** (`processed/`): `copt_global.pkl`, `cxta_global.pkl`, `per_element/cxta_<ELEM>_processed.pkl`

### Step 3 — Surrogate Training

#### `scripts/surrogate_models.py` — XGBoost + Neural Network

- **XGBoost**: GridSearchCV over `n_estimators` ∈ {100, 200}, `max_depth` ∈ {3, 4}, `learning_rate` ∈ {0.01, 0.1}; 5-fold CV, R² scoring
- **Neural Network** (TensorFlow/Keras): Dense(64) → Dropout(0.2) → Dense(32) → Dropout(0.2) → Dense(1); Adam (lr = 0.001); early stopping (patience = 20); up to 200 epochs

#### `scripts/gp_surrogate_models.py` — Gaussian Process Regression

- **Kernel**: ConstantKernel(1.0) × Matérn(ν = 1.5)
- **Noise regularization**: α = 0.01
- **Optimizer restarts**: 10 (`random_state = 42`)

Both scripts train:
- One global model across all five elements (COPT and CXTA)
- Five per-element CXTA models (Mo, Nb, Ta, V, W)

**Outputs** (`processed/`):
```
copt_models/         xgb_copt_tc.pkl, gp_copt_tc.pkl, nn_copt_tc.keras
cxta_models/         xgb_cxta_global_tc.pkl, gp_cxta_global_tc.pkl, nn_cxta_global_tc.keras
per_element/models/  xgb_cxta_<ELEM>_tc.pkl, gp_cxta_<ELEM>_tc.pkl, nn_cxta_<ELEM>_tc.keras
```

### Step 4 — Interpretation: `scripts/interpretation.py`

Model explainability and diagnostics for trained surrogates:
- Parity plots and residual histograms (XGBoost vs. Neural Network)
- Feature correlation heatmaps
- XGBoost native + permutation-based feature importance
- SHAP summary plots
- Partial Dependence Plots (PDP)
- Metrics summary: R², RMSE, MAE → `results_v2/<name>/metrics_summary_<name>.json`

**Outputs**: `results_v2/COPT_all/`, `results_v2/CXTA_all/`

### Step 5 — SHAP Figures: `scripts/shap_figures.py`

Generates three publication-ready SHAP figures:
- Fig 4a: Beeswarm for global COPT
- Fig 4b: Beeswarm for global CXTA
- Fig 4c: Grouped bar for per-element systems

**Outputs**: `results_v2/shap/fig4{a,b,c}_*.png`

### Step 6 — Validation Input: `scripts/create_validation_input.py`

Prepares ML-ready validation input from literature CALPHAD data:
- Reads `experimental_data_phase_diagram/thermodynamicData_11June2025.xlsx`
- Appends surrogate predictions (XGBoost + GPR)
- **Outputs**: `experimental_data_phase_diagram/validation_input_ml.csv`, `validation_audit_log.csv`

### Step 7 — Existence Domain Mapping: `scripts/topology_classifier.py`

Uses trained surrogates to compute topology (MO / SI / uncertain) across a 2-D grid:
- **Grid**: $L_0^\beta$ and $L_0^\alpha$ each swept 0–50,000 J/mol in 2,500 J/mol steps (21 × 21 = 441 points per element)
- **Fixed**: $L_1^\beta = 0$, $L_2^\beta = 0$
- Runs for all five elements plus a global combined map
- **Outputs**: `results_v2/{elem}_existence_domain{_3class}.png`, `experimental_data_phase_diagram/validation_results_corrected.csv`

### Step 8 — Publication Figures

| Script | Output |
|--------|--------|
| `scripts/existence_domain_maps_pub.py` | `results_v2/existence_maps_pub/{surr}_Ti-{elem}.png` |
| `scripts/fig7_combined.py` | `results_v2/fig7/{Ti-Mo, Ti-Nb, Ti-Ta, Ti-V, Ti-W, GLOBAL}.png` |
| `scripts/fig_validation_overlay_v2.py` | `results_v2/Fig_validation_Ti{Mo,Nb}.png` |
| `scripts/make_validation_TaTaVW.py` | `results_v2/Fig_validation_Ti{Ta,V,W}.png` |

---

## File Structure

```
ed/
│
├── scripts/                            # All pipeline scripts
│   ├── gen_dataset.py                  # Step 1: parameter sweep + Java calls
│   ├── data_preprocessing_2.py         # Step 2: cleaning, filtering, splitting
│   ├── surrogate_models.py             # Step 3a: XGBoost + Neural Network training
│   ├── gp_surrogate_models.py          # Step 3b: Gaussian Process training
│   ├── interpretation.py               # Step 4: parity plots, SHAP, PDP, metrics
│   ├── shap_figures.py                 # Step 5: publication SHAP figures
│   ├── create_validation_input.py      # Step 6: ML-ready validation input
│   ├── topology_classifier.py          # Step 7: existence domain maps
│   ├── existence_domain_maps_pub.py    # Step 8a: publication existence maps
│   ├── fig7_combined.py                # Step 8b: Figure 7 panels
│   ├── fig_validation_overlay_v2.py    # Step 8c: validation overlay (Mo, Nb)
│   ├── make_validation_TaTaVW.py       # Step 8d: validation overlay (Ta, V, W)
│   ├── extract_methodology_stats_260115.py  # Utility: methodology statistics
│   └── summarize_evaluations.py        # Utility: metrics summary
│
├── data/
│   └── parsed_results.csv              # 5,714 raw converged simulations
│
├── processed/
│   ├── copt_global.pkl                 # Scaled COPT train/val/test splits
│   ├── cxta_global.pkl                 # Scaled CXTA global splits
│   ├── copt_models/                    # Trained T_copt surrogates
│   ├── cxta_models/                    # Trained T_beta global surrogates
│   └── per_element/                    # Element-specific data and models
│
├── results_v2/                         # All current results and figures
│   ├── COPT_all/                       # Global COPT metrics + diagnostic plots
│   ├── CXTA_all/                       # Global CXTA metrics + diagnostic plots
│   ├── existence_maps_pub/             # Publication existence domain maps
│   ├── fig7/                           # Figure 7 panels
│   ├── shap/                           # SHAP publication figures
│   └── Fig_validation_Ti*.png          # Experimental validation overlays
│
├── experimental_data_phase_diagram/
│   ├── thermodynamicData_11June2025.xlsx    # Literature CALPHAD parameters
│   ├── validation_input_ml.csv              # Formatted for ML query
│   ├── validation_groundtruth_final_v2.csv  # Ground truth topology labels
│   ├── validation_results_corrected.csv     # Surrogate predictions vs. experiment
│   └── validation_audit_log.csv             # Source verification log
│
├── archive/                            # Superseded scripts and results
├── CLAUDE.md                           # AI assistant instructions
└── README.md                           # This file
```

---

## Dependencies

- Python 3.11
- `xgboost`, `tensorflow`, `scikit-learn`, `numpy`, `pandas`
- `matplotlib`, `seaborn`
- `shap` (optional, for interpretation)
- Java JDK 13 (for data generation only)

---

## Reproducing the Results

Run all commands from the project root (`ed/`):

```bash
# Step 1 — Generate raw data (requires Java JDK 13)
python scripts/gen_dataset.py

# Step 2 — Preprocess
python scripts/data_preprocessing_2.py

# Step 3 — Train surrogates
python scripts/surrogate_models.py
python scripts/gp_surrogate_models.py

# Step 4–5 — Evaluate and interpret
python scripts/interpretation.py
python scripts/shap_figures.py

# Step 6–7 — Validation and existence domains
python scripts/create_validation_input.py
python scripts/topology_classifier.py

# Step 8 — Publication figures
python scripts/existence_domain_maps_pub.py
python scripts/fig7_combined.py
python scripts/fig_validation_overlay_v2.py
python scripts/make_validation_TaTaVW.py
```

Pre-generated results (`data/parsed_results.csv`, `processed/`, `results_v2/`) are included and can be used directly from Step 4 onward without re-running the Java engine.
