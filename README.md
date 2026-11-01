# Thermodynamically constrained ML surrogates for Ti–X existence domains

Code and data for the manuscript "Thermodynamically Constrained Machine-Learning Surrogates for Mapping Phase-Diagram Existence Domains in Ti–X Binary Systems" (J. Phase Equilib. Diffus., manuscript JPED-26-05-3094).

Surrogates (XGBoost and Gaussian process regression) replace cluster-variation-method (CVM) calculations. They predict the β-phase consolute temperature Tc and the α–β transus temperature Tαβ for Ti–Mo, Ti–Nb, Ti–Ta, Ti–V and Ti–W. The topology is monotectoid (MO) if Tc > Tαβ and simple isomorphous (SI) otherwise.

## Contents

| Path | Purpose |
|---|---|
| `data/parsed_results.csv` | 5714 CVM runs with valid outputs (columns: element, L0_b, L1_b, L2_b, L0_a, T_beta, T_copt) |
| `data/experimental/` | Literature CALPHAD parameters and the validation tables |
| `results/test_set_metrics.csv` | Validation and test-set metrics reported in the paper and the Supplement |
| `results/xgb_gpr_validation_points.csv` | The twelve literature assessments with surrogate predictions (input to Figures 4–6 and Table S2) |
| `scripts/` | Pipeline and figure scripts (see below) |

The trained models (about 250 MB) are not included. Steps 2 and 3 retrain them. XGBoost takes under a minute. GPR is much slower, and the two global models take the longest.

## Parameter sweep

L0β: 5000, 7500, 10000, 12500, 15000, 17500, 20000, 30000, 40000, 50000 J/mol.
L1β: 0 to 25000 J/mol in steps of 5000.
L2β: 0 to 3000 J/mol in steps of 1000.
L0α: 5000, 10000, 15000, 20000, 30000, 40000, 50000 J/mol.
L1α = L2α = 0.

After removing non-converged runs and the 1500 K sentinel, 5714 runs remain. An Isolation Forest filter (contamination 0.05, random_state 42) leaves 5431 samples. The split is 70/15/15 (training, validation, test) with random_state 42.

## Running the pipeline

Run all commands from this folder with `PYTHONPATH=scripts`.

1. `scripts/gen_dataset.py` (optional). It regenerates the sweep and needs the expCVM Java engine, which is not included. Skip it and use `data/parsed_results.csv`.
2. `scripts/data_preprocessing_2.py` filters the data, splits it and writes `models/*.pkl`.
3. `scripts/surrogate_models.py` trains XGBoost. `scripts/gp_surrogate_models.py` trains the GPR models. TensorFlow is optional, and only the neural-network baseline uses it.
4. `scripts/evaluate_test_set.py`, then `scripts/evaluate_test_set_global_cxta.py`, write `results/test_set_metrics.csv`. Run them in this order, because the second script appends to the file.
5. `scripts/create_validation_input.py` and `scripts/topology_classifier.py` classify the literature assessments with the current models. They are exploratory. The paper's validation points are in `results/xgb_gpr_validation_points.csv`.
6. Figures:
   - Figures 1 and 2: `regenerate_fig1_fig2_units.py`
   - Figure 3 (SHAP): `shap_figures.py`
   - Figures 4–6: `revise_figures_456.py`
   - L1β slices: `existence_domain_maps_L1b_slices.py`
7. Revision 3 analyses: `revision3_analysis.py` (Redlich–Kister terms, Figure S5, and the L1β effect for Figure S6), `revision3_flip_gpr.py` (L1β sensitivity, Table S2) and `revision3_parity_figs.py` (test-set parity plots, Figures S3 and S4).

## Requirements

See `requirements.txt`. The versions listed there were used for the paper.

## Citation

Please cite the paper (add the DOI after publication).
