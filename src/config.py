"""Project constants, rock facies definitions, and training hyperparameters."""

DATA_URL = "https://raw.githubusercontent.com/seg/2016-ml-contest/master/facies_vectors.csv"

CORE_LOGS = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE"]
CAT_COLS = ["Formation"]
TARGET_COL = "Facies"
GROUP_COL = "Well Name"
DEPTH_COL = "Depth"

# Columns excluded from training inputs to avoid identity and elevation leakage.
DROP_COLS = [TARGET_COL, GROUP_COL, DEPTH_COL]

FACIES_NAMES = {
    1: "SS (Sandstone)",
    2: "CSiS (Coarse Siltstone)",
    3: "FSiS (Fine Siltstone)",
    4: "SiSH (Marine Silt/Shale)",
    5: "MS (Mudstone Limestone)",
    6: "WS (Wackestone Limestone)",
    7: "D (Dolomite)",
    8: "PS (Packstone Limestone)",
    9: "BS (Bafflestone Limestone)",
}

# Physically adjacent facies defined by the SEG 2016 ML Contest (Hall, 2016).
ADJACENT_FACIES = {
    1: {1, 2},
    2: {1, 2, 3},
    3: {2, 3},
    4: {4, 5},
    5: {4, 5, 6},
    6: {5, 6, 7, 8},
    7: {6, 7, 8},
    8: {6, 7, 8, 9},
    9: {7, 8, 9},
}

DEFAULT_CATBOOST_PARAMS = {
    "loss_function": "MultiClass",
    "eval_metric": "MultiClass",
    "iterations": 1500,
    "learning_rate": 0.04,
    "depth": 6,
    "l2_leaf_reg": 5.0,
    "early_stopping_rounds": 100,
    "verbose": 0,
}

SMOOTHING_SIGMA = 1.2
RANDOM_SEED = 42
