import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/processed/model_ready.csv"
MODEL_PATH = "models/final_model.pkl"
SCALER_PATH = "models/scaler.pkl"

def main():
    df = pd.read_csv(DATA_PATH)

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

    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    df["prediction"] = preds
    df["error"] = df["prediction"] - df["future_spend"]
    df["abs_error"] = df["error"].abs()

    # Spend segments
    low_q = df["future_spend"].quantile(0.3)
    high_q = df["future_spend"].quantile(0.7)

    df["spend_segment"] = np.where(
        df["future_spend"] <= low_q, "Low",
        np.where(df["future_spend"] >= high_q, "High", "Medium")
    )

    # Payment stability
    median_pc = df["payment_consistency"].median()
    df["payment_stability"] = np.where(
        df["payment_consistency"] <= median_pc, "Stable", "Unstable"
    )

    # Group evaluation
    results = []

    for seg in df["spend_segment"].unique():
        subset = df[df["spend_segment"] == seg]
        mae = mean_absolute_error(subset["future_spend"], subset["prediction"])
        rmse = np.sqrt(mean_squared_error(subset["future_spend"], subset["prediction"]))
        r2 = r2_score(subset["future_spend"], subset["prediction"])

        results.append({
            "segment": seg,
            "count": len(subset),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv("models/stress_test_by_spend.csv", index=False)

    # Payment stability analysis
    stability_results = []

    for stab in df["payment_stability"].unique():
        subset = df[df["payment_stability"] == stab]
        mae = mean_absolute_error(subset["future_spend"], subset["prediction"])
        rmse = np.sqrt(mean_squared_error(subset["future_spend"], subset["prediction"]))
        r2 = r2_score(subset["future_spend"], subset["prediction"])

        stability_results.append({
            "stability": stab,
            "count": len(subset),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    stability_df = pd.DataFrame(stability_results)
    stability_df.to_csv("models/stress_test_by_stability.csv", index=False)

    print("\n📊 Stress Test by Spend Segment")
    print(results_df)

    print("\n📊 Stress Test by Payment Stability")
    print(stability_df)

    print("\n✅ Stress testing completed.")

if __name__ == "__main__":
    main()
