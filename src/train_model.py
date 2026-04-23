import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier


DATA_FILE = "data/ad_interactions.csv"
MODEL_FILE = "model/ad_ranking_model.pkl"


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
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print(f"Model Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {auc:.4f}")

    joblib.dump(pipeline, MODEL_FILE)
    print(f"Saved model to {MODEL_FILE}")


if __name__ == "__main__":
    main()