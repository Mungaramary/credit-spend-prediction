import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

DATA_PATH = "data/processed/model_ready.csv"
MODEL_DIR = "models"

def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop("future_spend", axis=1)
    y = df["future_spend"]
    return X, y

def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n📊 {model_name} Performance")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.3f}")

    return {"model": model_name, "mae": mae, "rmse": rmse, "r2": r2}

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y = load_data()

    # Time-aware split (NO SHUFFLE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    results = []

    # 1️⃣ Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    results.append(evaluate_model(y_test, lr_preds, "Linear Regression"))
    joblib.dump(lr, f"{MODEL_DIR}/linear_regression.pkl")

    # 2️⃣ Random Forest
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    results.append(evaluate_model(y_test, rf_preds, "Random Forest"))
    joblib.dump(rf, f"{MODEL_DIR}/random_forest.pkl")

    # Save metrics
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{MODEL_DIR}/baseline_metrics.csv", index=False)

    print("\n✅ Baseline models trained and saved.")
    print(results_df)

if __name__ == "__main__":
    main()
