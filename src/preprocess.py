import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

RAW_PATH = "data/raw/UCI_Credit_Card.csv"
PROCESSED_PATH = "data/processed/model_ready.csv"

def load_data():
    df = pd.read_csv(RAW_PATH)
    df.rename(columns={"PAY_0": "PAY_1"}, inplace=True)
    return df

def create_target(df):
    # Future spend = average bill amount of months 4,5,6
    df["future_spend"] = df[["BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]].mean(axis=1)
    return df

def feature_engineering(df):
    df["avg_bill_last_3"] = df[["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"]].mean(axis=1)
    df["avg_payment_last_3"] = df[["PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]].mean(axis=1)
    
    df["utilization_ratio"] = df["avg_bill_last_3"] / (df["LIMIT_BAL"] + 1)
    
    df["payment_consistency"] = df[["PAY_1", "PAY_2", "PAY_3"]].std(axis=1)
    
    return df

def prepare_model_data(df):
    features = [
        "LIMIT_BAL",
        "avg_bill_last_3",
        "avg_payment_last_3",
        "utilization_ratio",
        "payment_consistency",
        "AGE"
    ]
    
    X = df[features]
    y = df["future_spend"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, "models/scaler.pkl")

    model_df = pd.DataFrame(X_scaled, columns=features)
    model_df["future_spend"] = y.values

    return model_df

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    df = load_data()
    df = create_target(df)
    df = feature_engineering(df)
    model_df = prepare_model_data(df)

    model_df.to_csv(PROCESSED_PATH, index=False)
    print("✅ Processed data saved to:", PROCESSED_PATH)

if __name__ == "__main__":
    main()
