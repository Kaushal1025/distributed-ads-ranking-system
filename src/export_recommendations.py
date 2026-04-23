import pandas as pd
import joblib

DATA_FILE = "data/ad_interactions.csv"
MODEL_FILE = "model/ad_ranking_model.pkl"
OUTPUT_FILE = "output/recommendations.csv"


def main():
    df = pd.read_csv(DATA_FILE)
    model = joblib.load(MODEL_FILE)

    features = [
        "user_id",
        "ad_id",
        "campaign_id",
        "user_age",
        "device_type",
        "region",
        "category"
    ]

    candidates = df.drop_duplicates(subset=["user_id", "ad_id"]).copy()
    candidates["ranking_score"] = model.predict_proba(candidates[features])[:, 1]

    recommendations = (
        candidates.sort_values(["user_id", "ranking_score"], ascending=[True, False])
        .groupby("user_id")
        .head(5)
    )

    recommendations.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved recommendations to {OUTPUT_FILE}")
    print(recommendations.head(10))


if __name__ == "__main__":
    main()