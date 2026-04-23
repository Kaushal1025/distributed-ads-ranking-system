# Run Commands

## Create virtual environment

```bash
python3.11 -m venv venv
source venv/bin/activate

Install dependencies
pip install pandas numpy scikit-learn tensorflow joblib

Generate interaction data
python src/generate_interactions.py

Train ranking model
python src/train_model.py

Recommend ads for one user
python src/recommend_ads.py

Export recommendations
python src/export_recommendations.py

