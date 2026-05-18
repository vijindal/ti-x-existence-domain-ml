#!/usr/bin/env python3
"""
create_validation_input.py

Creates ML validation input from experimental CALPHAD Excel tables.
Adds surrogate predictions (XGBoost + GPR) for T_copt, T_beta, and topology.

Design principles:
- Global COPT surrogate (element-independent)
- Per-element CXTA surrogates preferred
- Global CXTA used only if encoder is available
- Topology is derived, not learned
"""

import os
import pandas as pd
import numpy as np
import re
from utils import load_pickle, classify_topology

# ==========================
# CONFIGURATION
# ==========================

INPUT_EXCEL = "data/experimental/thermodynamicData_11June2025.xlsx"
OUTPUT_ML = "data/experimental/validation_input_ml.csv"
OUTPUT_AUDIT = "data/experimental/validation_audit_log.csv"

SUPPORTED_SYSTEMS = {"Nb-Ti", "Mo-Ti", "Ta-Ti", "V-Ti", "W-Ti"}

PROCESSED_DIR = "../models"

# Global COPT
COPT_DATA = f"{PROCESSED_DIR}/copt_global.pkl"
XGB_COPT = f"{PROCESSED_DIR}/copt_models/xgb_copt_tc.pkl"
GPR_COPT = f"{PROCESSED_DIR}/copt_models/gp_copt_tc.pkl"

# Global CXTA (optional fallback)
CXTA_DATA = f"{PROCESSED_DIR}/cxta_global.pkl"
XGB_CXTA_GLOBAL = f"{PROCESSED_DIR}/cxta_models/xgb_cxta_global_tc.pkl"
GPR_CXTA_GLOBAL = f"{PROCESSED_DIR}/cxta_models/gp_cxta_global_tc.pkl"

# Per-element CXTA
PER_ELEM_DATA_DIR = f"{PROCESSED_DIR}/per_element"
PER_ELEM_MODEL_DIR = f"{PROCESSED_DIR}/per_element/models"


# ==========================
# UTILITIES
# ==========================

def parse_numeric(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(" ", "")
    m = re.match(r"([+-]?\d+(\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def convert_to_j_per_mol(value, unit):
    if pd.isna(value):
        return np.nan
    if isinstance(unit, str):
        u = unit.lower()
        if "j/g.at" in u or "j/g-at" in u:
            return value * 1000.0
        if "mev/at" in u:
            return value * 96.485
    return value




# ==========================
# LOAD GLOBAL MODELS
# ==========================

copt_data = load_pickle(COPT_DATA)
scaler_copt = copt_data["scaler"]

xgb_copt = load_pickle(XGB_COPT)
gpr_copt = load_pickle(GPR_COPT)

# Try loading global CXTA encoder (may not exist)
if os.path.exists(CXTA_DATA):
    cxta_global_data = load_pickle(CXTA_DATA)
    scaler_cxta_global = cxta_global_data.get("scaler")
    encoder = cxta_global_data.get("encoder", None)
    if encoder is not None:
        xgb_cxta_global = load_pickle(XGB_CXTA_GLOBAL)
        gpr_cxta_global = load_pickle(GPR_CXTA_GLOBAL)
else:
    encoder = None


# ==========================
# MAIN PROCESSING
# ==========================

def main():
    df = pd.read_excel(INPUT_EXCEL)

    records = []
    audit = []

    for idx, row in df.iterrows():

        system = str(row.get("System", "")).strip()
        if system not in SUPPORTED_SYSTEMS:
            audit.append((idx, system, "SKIPPED", "Unsupported system"))
            continue

        element = system.split("-")[0]

        # ---- Parse parameters ----
        L0b = convert_to_j_per_mol(parse_numeric(row.get("L0_beta")), row.get("Unit"))
        L1b = convert_to_j_per_mol(parse_numeric(row.get("L1_beta")), row.get("Unit"))
        L2b = convert_to_j_per_mol(parse_numeric(row.get("L2_beta")), row.get("Unit"))
        L0a = convert_to_j_per_mol(parse_numeric(row.get("L0_alpha")), row.get("Unit"))

        assumption = "none"

        if pd.isna(L1b):
            L1b = 0.0
            assumption = "L1_beta_assumed_zero"
        if pd.isna(L2b):
            L2b = 0.0
            assumption = assumption + "|L2_beta_assumed_zero" if assumption != "none" else "L2_beta_assumed_zero"

        if pd.isna(L0b) or pd.isna(L0a):
            audit.append((idx, system, "SKIPPED", "Missing L0"))
            continue

        # ==========================
        # COPT PREDICTION (GLOBAL)
        # ==========================

        X_copt = scaler_copt.transform([[L0b, L1b, L2b]])
        tcopt_xgb = float(xgb_copt.predict(X_copt)[0])
        tcopt_gpr = float(gpr_copt.predict(X_copt)[0])

        # ==========================
        # CXTA PREDICTION (PER-ELEMENT PREFERRED)
        # ==========================

        X_cxta_base = np.array([[L0b, L1b, L2b, L0a]])

        per_elem_data_path = f"{PER_ELEM_DATA_DIR}/cxta_{element}_processed.pkl"
        per_elem_xgb_path = f"{PER_ELEM_MODEL_DIR}/xgb_cxta_{element}_tc.pkl"
        per_elem_gpr_path = f"{PER_ELEM_MODEL_DIR}/gp_cxta_{element}_tc.pkl"

        if os.path.exists(per_elem_data_path):
            data_elem = load_pickle(per_elem_data_path)
            scaler_elem = data_elem["scaler"]
            X_elem = scaler_elem.transform(X_cxta_base)

            xgb_elem = load_pickle(per_elem_xgb_path)
            gpr_elem = load_pickle(per_elem_gpr_path)

            tbeta_xgb = float(xgb_elem.predict(X_elem)[0])
            tbeta_gpr = float(gpr_elem.predict(X_elem)[0])

        else:
            # ---- Fallback to global CXTA only if encoder exists ----
            if encoder is None:
                raise RuntimeError(
                    f"No per-element CXTA model and no encoder for global CXTA ({element})."
                )

            X_scaled = scaler_cxta_global.transform(X_cxta_base)
            elem_df = pd.DataFrame({"element1": [element]})
            elem_enc = encoder.transform(elem_df)
            if hasattr(elem_enc, "toarray"):
                elem_enc = elem_enc.toarray()

            X_global = np.hstack([X_scaled, elem_enc])

            tbeta_xgb = float(xgb_cxta_global.predict(X_global)[0])
            tbeta_gpr = float(gpr_cxta_global.predict(X_global)[0])

        topo_xgb = classify_topology(tcopt_xgb, tbeta_xgb)
        topo_gpr = classify_topology(tcopt_gpr, tbeta_gpr)

        records.append({
            "system": system,
            "element": element,
            "l0_b": L0b,
            "l1_b": L1b,
            "l2_b": L2b,
            "l0_a": L0a,
            "assumption": assumption,
            "reported_topology": row.get("Phase Diagram Toplogy"),
            "reference": row.get("Paper details"),

            # --- XGBoost ---
            "T_copt_pred_xgb": tcopt_xgb,
            "T_beta_pred_xgb": tbeta_xgb,
            "predicted_topology_xgb": topo_xgb,

            # --- GPR ---
            "T_copt_pred_gpr": tcopt_gpr,
            "T_beta_pred_gpr": tbeta_gpr,
            "predicted_topology_gpr": topo_gpr
        })

        audit.append((idx, system, "USED", assumption))

    df_out = pd.DataFrame(records)
    df_audit = pd.DataFrame(audit, columns=["row", "system", "status", "assumption"])

    df_out.to_csv(OUTPUT_ML, index=False)
    df_audit.to_csv(OUTPUT_AUDIT, index=False)

    print(f"\n✅ Validation dataset written to: {OUTPUT_ML}")
    print(f"📋 Audit log written to: {OUTPUT_AUDIT}")
    print(f"Total usable validation cases: {len(df_out)}")


if __name__ == "__main__":
    main()
