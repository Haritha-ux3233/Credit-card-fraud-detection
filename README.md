# Credit Card Fraud Detection - Web App

Random Forest + XGBoost + Quantum VQC, combined by equal-weight soft voting.

## Folder layout
fraud-app/
  app.py            Flask backend (loads models, /api/predict)
  index.html        Website (served by app.py)
  export_models.py  Paste into the LAST cell of your Colab notebook
  requirements.txt
  models/           Created from models.zip (see step 1)

## Steps
1. Colab: run export_models.py as a new last cell. It downloads models.zip.
   Unzip it here so you have fraud-app/models/ (scaler, pca, rf, xgb, vqc, samples).
2. pip install -r requirements.txt
3. python app.py
4. Open http://localhost:5000  (do not double-click index.html)

## Note
The pickled models must be loaded with versions close to those used in Colab
(scikit-learn, xgboost). If loading fails, run: pip install -U scikit-learn xgboost
