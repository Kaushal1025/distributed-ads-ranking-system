import pandas as pd
import joblib


DATA_FILE = "data/ad_interactions.csv"
MODEL_FILE = "model/ad_ranking_model.pkl"


def recommend_ads(user_id, top_n=10):
    df = pd.read_csv(DATA_FILE)
    model = joblib.load(MODEL_FILE)

    user_rows = df[df["user_id"] == user_id]

    if user_rows.empty:
        print(f"No data found for user_id={user_id}")
        return

    candidate_ads = user_rows.drop_duplicates(subset=["ad_id"]).copy()

    features = [
        "user_id",
        "ad_id",
        "campaign_id",
        "user_age",
        "device_type",
        "region",
        "category"
    ]

    candidate_ads["ranking_score"] = model.predict_proba(candidate_ads[features])[:, 1]

    recommendations = candidate_ads.sort_values(
        by="ranking_score",
        ascending=False
    ).head(top_n)

    print(f"\nTop {top_n} recommended ads for user {user_id}:\n")
    print(recommendations[[
        "user_id",
        "ad_id",
        "campaign_id",
        "category",
        "device_type",
        "region",
        "ranking_score"
    ]])


if __name__ == "__main__":
    recommend_ads(user_id=1825, top_n=10)