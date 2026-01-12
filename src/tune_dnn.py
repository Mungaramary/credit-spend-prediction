import pandas as pd
import numpy as np
import os
import tensorflow as tf
import keras_tuner as kt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/processed/model_ready.csv"
MODEL_DIR = "models/tuning"

def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop("future_spend", axis=1).values
    y = df["future_spend"].values
    return X, y

def build_model(hp):
    model = tf.keras.Sequential()

    # Number of layers
    num_layers = hp.Int("num_layers", 2, 4)

    for i in range(num_layers):
        model.add(
            tf.keras.layers.Dense(
                units=hp.Int(f"units_{i}", min_value=32, max_value=256, step=32),
                activation="relu"
            )
        )
        model.add(
            tf.keras.layers.Dropout(
                hp.Float(f"dropout_{i}", 0.1, 0.5, step=0.1)
            )
        )

    model.add(tf.keras.layers.Dense(1))

    lr = hp.Choice("learning_rate", [1e-2, 1e-3, 5e-4])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="mse"
    )

    return model

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    tuner = kt.RandomSearch(
        build_model,
        objective="val_loss",
        max_trials=15,
        executions_per_trial=1,
        directory=MODEL_DIR,
        project_name="credit_spend_dnn"
    )

    tuner.search(
        X_train, y_train,
        validation_split=0.2,
        epochs=60,
        batch_size=32,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            )
        ],
        verbose=1
    )

    best_model = tuner.get_best_models(num_models=1)[0]

    preds = best_model.predict(X_test).flatten()

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n🏆 Best Tuned DNN Performance")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.3f}")

    best_model.save("models/dnn_tuned.h5")
    print("\n✅ Tuned DNN model saved.")

if __name__ == "__main__":
    main()
