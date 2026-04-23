import random
import numpy as np
import pandas as pd


OUTPUT_FILE = "data/ad_interactions.csv"
NUM_ROWS = 100000

random.seed(42)
np.random.seed(42)


def generate_data():
    rows = []

    for _ in range(NUM_ROWS):
        user_id = random.randint(1, 10000)
        ad_id = random.randint(1, 500)
        campaign_id = random.randint(1, 50)

        user_age = random.randint(18, 65)
        device_type = random.choice(["mobile", "desktop", "tablet"])
        region = random.choice(["US", "CA", "UK", "IN", "DE"])
        category = random.choice(["sports", "fashion", "tech", "gaming", "finance"])

        base_ctr = {
            "sports": 0.08,
            "fashion": 0.10,
            "tech": 0.12,
            "gaming": 0.14,
            "finance": 0.06
        }[category]

        device_boost = 0.03 if device_type == "mobile" else 0.01
        age_boost = 0.02 if 18 <= user_age <= 34 else 0.0

        click_probability = min(base_ctr + device_boost + age_boost, 0.35)
        clicked = np.random.binomial(1, click_probability)

        rows.append({
            "user_id": user_id,
            "ad_id": ad_id,
            "campaign_id": campaign_id,
            "user_age": user_age,
            "device_type": device_type,
            "region": region,
            "category": category,
            "clicked": clicked
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_data()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Generated {len(df)} interactions at {OUTPUT_FILE}")
    print(df.head())