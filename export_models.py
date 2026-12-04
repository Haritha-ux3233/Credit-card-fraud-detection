# ===== Paste this as a NEW CELL at the very end of your Colab notebook and run it =====
import joblib, json, torch, os
os.makedirs("models", exist_ok=True)

joblib.dump(scaler,        "models/scaler.joblib")
joblib.dump(pca,           "models/pca.joblib")
joblib.dump(quantum_scaler,"models/quantum_scaler.joblib")
joblib.dump(rf_original,   "models/rf.joblib")
joblib.dump(xgb_original,  "models/xgb.joblib")
torch.save(qml_final_original_model.state_dict(), "models/vqc.pt")

# Sample transactions for the "Load example" buttons (raw, unscaled values)
cols = list(X_test.columns)
fraud = X_test[y_test == 1].head(5)
legit = X_test[y_test == 0].head(5)
json.dump({"columns": cols,
           "fraud": fraud.values.tolist(),
           "legit": legit.values.tolist()},
          open("models/samples.json", "w"))

!zip -r models.zip models
from google.colab import files
files.download("models.zip")
