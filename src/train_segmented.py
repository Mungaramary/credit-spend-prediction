import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from utils import assign_spend_segment

DATA_PATH = "data/processed/train.csv"
TARGET = "future_spend"
df = pd.read_csv(DATA_PATH)
df = assign_spend_segment(df)

FEATURES = [col for col in df.columns if col not in [TARGET, "segment"]]

for segment in ["low", "medium", "high"]:
    seg_df = df[df["segment"] == segment]

    X = seg_df[FEATURES]
    y = seg_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12 if segment == "high" else None,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    print(f"{segment.upper()} model MAE: {mae:.2f}")

    joblib.dump(model, f"models/dnn_{segment}.pkl")
