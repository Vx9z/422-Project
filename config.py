"""Central configuration for the CSE-422 mental-health prediction pipeline.

Every tunable knob lives here so the rest of the code stays generic.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "13.csv"
OUTPUT_DIR = ROOT / "output"

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20

# --------------------------------------------------------------------------- #
# Target feature (discrete) to predict
# --------------------------------------------------------------------------- #
# Pick ONE of the three clinical labels:
#   "Anxiety Label"    -> 4 classes (Minimal / Mild / Moderate / Severe)
#   "Stress Label"     -> 3 classes (Low / Moderate / High Perceived Stress)
#   "Depression Label" -> 6 classes
TARGET = "Anxiety Label"

# Severity ordering so confusion matrices / ROC plots read naturally.
CLASS_ORDER = {
    "Anxiety Label": ["Minimal Anxiety", "Mild Anxiety", "Moderate Anxiety", "Severe Anxiety"],
    "Stress Label": ["Low Stress", "Moderate Stress", "High Perceived Stress"],
    "Depression Label": [
        "No Depression",
        "Minimal Depression",
        "Mild Depression",
        "Moderate Depression",
        "Moderately Severe Depression",
        "Severe Depression",
    ],
}

# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
DEMOGRAPHIC_FEATURES = [
    "1. Age",
    "2. Gender",
    "5. Academic Year",
    "6. Current CGPA",
    "7. Did you receive a waiver or scholarship at your university?",
]

# To make the problem cross-construct (e.g. "predict depression from anxiety
# and stress scores"), append the other scales' totals:
#   FEATURES = DEMOGRAPHIC_FEATURES + ["Stress Value", "Depression Value"]
FEATURES = DEMOGRAPHIC_FEATURES

# --------------------------------------------------------------------------- #
# Pre-processing switches
# --------------------------------------------------------------------------- #
USE_FEATURE_SELECTION = False   # enable SelectKBest(mutual_info) on one-hot features
K_BEST = 10                     # number of features to keep when selection is ON

# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
KMEANS_N_CLUSTERS = None        # None -> defaults to number of target classes
ELBOW_MAX_K = 10                # max k explored for the elbow plot
