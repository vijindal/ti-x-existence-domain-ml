"""
gen_dataset.py

Purpose:
---------
Automates parameter sweep for expCVM.06 simulations,
generating a dataset for machine learning.

Features:
---------
- Parameter sweep over L0_b, L1_b, L2_b, L0_a, and Element1.
- Robust handling of failed Java runs or default values.
- Outputs CSV dataset in the script directory.
- Parses both CXTA (T_beta) and COPT (T_copt) results.
"""

import os
import subprocess
import itertools
import logging
import csv
from pathlib import Path

# --------------------------
# 1. Configuration
# --------------------------
# Paths to the Java runtime and the expCVM project.
# Override these two variables when running on a different machine.
#JAVA_EXEC_PATH = r"C:\Program Files\Java\jdk-17.0.1\bin\java.exe"
JAVA_EXEC_PATH = r"C:\Program Files\Java\jdk-13.0.1\bin\java.exe"

# Root of the expCVM.06 project — defaults to a sibling "Codes" folder two
# levels above this script, but can be set to any absolute path if needed.
_SCRIPT_DIR = Path(__file__).resolve().parent
JAVA_PROJECT_ROOT = str(_SCRIPT_DIR.parents[2] / "Codes" / "expCVM.06")
JAVA_CLASSPATH    = str(Path(JAVA_PROJECT_ROOT) / "build" / "classes")

DATA_FOLDER = os.path.join(JAVA_PROJECT_ROOT, "data")
INPUT_FILENAME = "inputData-ed.txt"
INPUT_PATH = os.path.join(DATA_FOLDER, INPUT_FILENAME)

OUTPUT_CSV = os.path.join(str(Path(__file__).resolve().parents[1]), "data", "parsed_results.csv")
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

# --------------------------
# 2. Parameter lists
# --------------------------
ELEMENT_LIST = ["Mo", "Nb", "Ta", "V", "W"]
L0_B_VALUES = [5000, 7500, 10000, 12500, 15000, 17500, 20000, 30000, 40000, 50000]
# L0_B_VALUES = [0]
L1_B_VALUES = [0,5000,10000,15000,20000,25000]
L2_B_VALUES = [0, 1000,2000,3000]
L0_A_VALUES = [5000, 10000, 15000, 20000, 30000, 40000, 50000]
# L0_A_VALUES = [0]
# l1_a fixed to 0
L1_A_FIXED = 0

# --------------------------
# 3. Templates
# --------------------------
PHASE_TEMPLATE = """#version:210810
#compatible with: expcvm.06
#phaseData************************START#
A2-RK-1    {Element1}     Ti    sgte    6    0,0,0,0,0,0         1,0,1,0,1,0         {L0_b},{L0_T_b},{L1_b},{L1_T_b},{L2_b},{L2_T_b}    EmatRKBIN.txt
A3-RK-1    {Element1}     Ti    sgte    6    0,0,0,0,0,0         1,0,1,0,1,0         {L0_a},{L0_T_a},{L1_a},{L1_T_a},{L2_a},{L2_T_a}    EmatRKBIN.txt
#phaseData************************STOP#"""

EXPERIMENT_SECTION = """#exptData************************START#
1       COPT-A2-RK-1    1500     0.0     1.0    1.0   1500     0.5    0.0     pdcal
2       CXTA-A2-RK-1-A3-RK-1    0.0    0.0    0.01    1.0    1500    0.5    0.9    pdcal
#exptData************************STOP#"""

EMAT_SECTION = """
#EmatRKBIN.txt************************START#
1.    0.      0.      0.      0.      0.
0.    1.      0.      0.      0.      0.
0.    0.      1.      0.      0.      0.
0.    0.      0.      1.      0.      0.
0.    0.      0.      0.      1.      0.
0.    0.      0.      0.      0.      1.
#EmatRKBIN.txt************************STOP#
"""

# --------------------------
# 4. Logging setup
# --------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# --------------------------
# 5. Utilities
# --------------------------
def generate_input_file(Element1, l0_b, l1_b, l2_b, l0_a):
    """Create input file for expCVM.06 run."""
    with open(INPUT_PATH, 'w') as f:
        f.write("#version:210810\n")
        f.write("#compatible with: expcvm.06\n")
        f.write(PHASE_TEMPLATE.format(
            Element1=Element1,
            L0_b=l0_b, L0_T_b=0, L1_b=l1_b, L1_T_b=0, L2_b=l2_b, L2_T_b=0,
            L0_a=l0_a, L0_T_a=0, L1_a=L1_A_FIXED, L1_T_a=0, L2_a=0, L2_T_a=0
        ))
        f.write("\n")
        f.write(EXPERIMENT_SECTION)
        f.write("\n")
        f.write(EMAT_SECTION)

def run_java_model():
    """
    Run expCVM.06 Java model and return subprocess.CompletedProcess object.
    On exception/timeout returns a dict with key "error" and a message.
    """
    cmd = [JAVA_EXEC_PATH, "-cp", JAVA_CLASSPATH, "debug.Main"]
    try:
        process = subprocess.run(cmd, cwd=JAVA_PROJECT_ROOT, capture_output=True, text=True, timeout=60)
        return process
    except subprocess.TimeoutExpired as e:
        logger.exception("Java execution timed out")
        return {"error": f"timeout: {e}"}
    except FileNotFoundError as e:
        logger.exception("Java executable not found or wrong path")
        return {"error": f"file_not_found: {e}"}
    except Exception as e:
        logger.exception("Java execution failed with exception")
        return {"error": f"exception: {e}"}


def parse_stdout_for_temps(stdout):
    """
    Extract T_beta (CXTA) and T_copt (COPT) from Java stdout.
    Returns (T_beta, T_copt), None if parsing fails or value=1500.
    """
    t_beta = None
    t_copt = None
    if stdout:
        for line in stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 12:
                try:
                    temp_val = float(parts[9])
                    if "CXTA" in line and temp_val != 1500:
                        t_beta = temp_val
                    elif "COPT" in line and temp_val != 1500:
                        t_copt = temp_val
                except ValueError:
                    continue
    return t_beta, t_copt

# --------------------------
# 6. Main sweep
# --------------------------
def run_sweep():
    param_combinations = list(itertools.product(ELEMENT_LIST, L0_B_VALUES, L1_B_VALUES, L2_B_VALUES, L0_A_VALUES))
    logger.info(f"Starting sweep: {len(param_combinations)} runs")

    results = []

    for idx, (element, l0_b, l1_b, l2_b, l0_a) in enumerate(param_combinations, 1):
        label = f"{element}_L0b{l0_b}_L1b{l1_b}_L2b{l2_b}_L0a{l0_a}"
        logger.info(f"Running ({idx}/{len(param_combinations)}): {label}")

        generate_input_file(element, l0_b, l1_b, l2_b, l0_a)

        # Print the generated input file for verification
        # with open(INPUT_PATH, 'r') as f:
        #    input_contents = f.read()
        # logger.info(f"Generated input file ({INPUT_PATH}):\n{input_contents}")

        process = run_java_model()

        if isinstance(process, dict):
            logger.warning(f"{label}: Java run error — {process.get('error', 'unknown')}. Skipping.")
            continue

        if process.returncode != 0:
            logger.warning(f"{label}: Java run failed (exit {process.returncode}), skipping.")
            continue

        t_beta, t_copt = parse_stdout_for_temps(process.stdout)
        """
        if t_beta is not None or t_copt is not None:
            logger.info(f"{label}: T_beta = {t_beta}, T_copt = {t_copt}")
            results.append({
                "Element1": element,
                "L0_b": l0_b, "L1_b": l1_b, "L2_b": l2_b,
                "L0_a": l0_a,
                "T_beta": round(t_beta, 3) if t_beta is not None else None,
                "T_copt": round(t_copt, 3) if t_copt is not None else None
            })
        else:
            logger.warning(f"{label}: Invalid or default temperatures, skipping.")
        """
        # --- Detailed outcome handling ---
        if t_beta is None and t_copt is None:
            logger.warning(f"{label}: Both CXTA (T_beta) and COPT (T_copt) calculations failed or returned default 1500. Skipping.")
            continue

        if t_beta is None and t_copt is not None:
            logger.warning(f"{label}: CXTA (T_beta) calculation failed or missing. COPT succeeded with T_copt = {t_copt:.3f}.")
        elif t_beta is not None and t_copt is None:
            logger.warning(f"{label}: COPT (T_copt) calculation failed or missing. CXTA succeeded with T_beta = {t_beta:.3f}.")
        else:
            logger.info(f"{label}: Both CXTA and COPT succeeded — T_beta = {t_beta:.3f}, T_copt = {t_copt:.3f}.")

        # Always record whatever valid data we have
        results.append({
            "Element1": element,
            "L0_b": l0_b,
            "L1_b": l1_b,
            "L2_b": l2_b,
            "L0_a": l0_a,
            "T_beta": round(t_beta, 3) if t_beta is not None else None,
            "T_copt": round(t_copt, 3) if t_copt is not None else None
        })
    # --------------------------
    # 7. Save results
    # --------------------------
    if results:
        fieldnames = ["Element1", "L0_b", "L1_b", "L2_b", "L0_a", "T_beta", "T_copt"]
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entry in results:
                writer.writerow(entry)
        logger.info(f"Done! Results saved to: {OUTPUT_CSV}")
    else:
        logger.warning("No valid results to save.")

# --------------------------
# 8. Entry point
# --------------------------
if __name__ == "__main__":
    if not os.path.exists(JAVA_EXEC_PATH):
        logger.error(f"Java executable not found: {JAVA_EXEC_PATH}")
    else:
        logger.info(f"Java executable found: {JAVA_EXEC_PATH}")
        run_sweep()
