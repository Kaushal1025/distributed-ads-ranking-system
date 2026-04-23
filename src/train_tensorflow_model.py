import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, roc_auc_score


DATA_FILE = "data/ad_interactions.csv"
MODEL_FILE = "model/tensorflow_ad_ranking_model.keras"


def main():
    df = pd.read_csv(DATA_FILE)

    features = [
        "user_id",
        "ad_id",
        "campaign_id",
        "user_age",
        "device_type",
        "region",
        "category"
    ]

    target = "clicked"

    X = df[features]
    y = df[target]

    numeric_features = ["user_id", "ad_id", "campaign_id", "user_age"]
    categorical_features = ["device_type", "region", "category"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

    model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=5,
        batch_size=256,
        verbose=1
    )

    probabilities = model.predict(X_test).flatten()
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print(f"TensorFlow Model Accuracy: {accuracy:.4f}")
    print(f"TensorFlow ROC-AUC Score: {auc:.4f}")

    model.save(MODEL_FILE)
    print(f"Saved TensorFlow model to {MODEL_FILE}")


if __name__ == "__main__":
    main()