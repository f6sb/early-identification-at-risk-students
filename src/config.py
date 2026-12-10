"""Central configuration: paths, seed, and the target definition.

Keeping these in one place makes the experiment easy to audit and rerun:
every other module imports from here instead of hard-coding values.
"""

from pathlib import Path

# Repository root = parent of the src/ folder this file lives in.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PORTUGUESE_CSV = DATA_RAW_DIR / "student-por.csv"  # primary dataset
MATH_CSV = DATA_RAW_DIR / "student-mat.csv"  # external validation only

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# A student is labelled "at-risk" (positive class = 1) when the final
# grade G3 is below the Portuguese pass mark of 10 out of 20.
AT_RISK_THRESHOLD = 10
TARGET_COLUMN = "G3"

# G1 and G2 are the first- and second-period grades. They are strongly
# correlated with G3, so including them would leak near-target
# information and defeat the purpose of *early* identification: by the
# time G2 is known, intervention time is almost gone. They are excluded
# from the features on purpose (see README and data/README.md).
LEAKAGE_COLUMNS = ["G1", "G2"]
