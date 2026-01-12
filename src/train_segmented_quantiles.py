import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

# --------------------
# CONFIG
# --------------------
DATA_PATH = "data/processed/model_ready.csv"
MODEL_DIR = "models"

FEATURES = [
    "LIMIT_BAL",
    "avg_bill_last_3",
    "avg_payment_last_3",
    "utilization_ratio",
    "payment_consistency",
    "AGE"
]

TARGET = "future_spend"

SEGMENT_BOUNDS = {
    "low": (0.0, 0.30),
    "medium": (0.30, 0.70),
    "high": (0.70, 1.00)
}

QUANTILES = {
    "low": [0.20, 0.80],
    "medium": [0.25, 0.75],
    "high": [0.30, 0.70]
}

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------
# LOAD DATA
# --------------------
df = pd.read_csv(DATA_PATH)

# Assign segments using future spend distribution
df["segment"] = pd.qcut(
    df[TARGET],
    q=[0, 0.3, 0.7, 1.0],
    labels=["low", "medium", "high"]
)

# --------------------
# TRAIN MODELS
# --------------------
for segment in ["low", "medium", "high"]:
    seg_df = df[df["segment"] == segment]

    X = seg_df[FEATURES]
    y = seg_df[TARGET]

    for q in QUANTILES[segment]:
        model = GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42
        )

        model.fit(X, y)

        model_path = f"{MODEL_DIR}/{segment}_q{int(q*100)}.pkl"
        joblib.dump(model, model_path)

        print(f"✅ Saved {model_path}")

