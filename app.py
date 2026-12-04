import json, numpy as np, joblib, torch, torch.nn as nn, pennylane as qml
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder=".")
CORS(app)

# ---------- load everything exported from the notebook ----------
scaler  = joblib.load("models/scaler.joblib")
pca     = joblib.load("models/pca.joblib")
qscaler = joblib.load("models/quantum_scaler.joblib")
rf      = joblib.load("models/rf.joblib")
from xgboost import XGBClassifier; xgb = XGBClassifier(); xgb.load_model("models/xgb.json")
samples = json.load(open("models/samples.json"))
COLUMNS = samples["columns"]            # Time, V1..V28, Amount

# ---------- same quantum model as the notebook ----------
n_qubits, n_layers = 4, 2
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    for layer in range(n_layers):
        for i in range(n_qubits):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[n_qubits - 1, 0])
    return qml.expval(qml.PauliZ(0))

class HybridQuantumClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.quantum_weights = nn.Parameter(torch.zeros(n_layers, n_qubits, 2, dtype=torch.float64))
        self.classical_layer = nn.Sequential(
            nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1)).double()
    def forward(self, x):
        q = torch.stack([quantum_circuit(s, self.quantum_weights) for s in x]).reshape(-1, 1)
        return self.classical_layer(q).squeeze(-1)

vqc = HybridQuantumClassifier()
vqc.load_state_dict(torch.load("models/vqc.pt", map_location="cpu"))
vqc.eval()

# ---------- routes ----------
@app.get("/")
def home():
    return send_from_directory(".", "index.html")

@app.get("/api/meta")
def meta():
    return jsonify(columns=COLUMNS)

@app.get("/api/sample")
def sample():
    kind = request.args.get("kind", "legit")
    rows = samples[kind]
    return jsonify(values=rows[np.random.randint(len(rows))])

@app.post("/api/predict")
def predict():
    vals = request.get_json(force=True).get("values", [])
    if len(vals) != len(COLUMNS):
        return jsonify(error=f"Expected {len(COLUMNS)} values, got {len(vals)}"), 400
    try:
        x = np.array(vals, dtype=float).reshape(1, -1)
    except ValueError:
        return jsonify(error="All values must be numbers"), 400

    xs = scaler.transform(x)
    p_rf  = float(rf.predict_proba(xs)[0, 1])
    p_xgb = float(xgb.predict_proba(xs)[0, 1])

    xq = np.clip(qscaler.transform(pca.transform(xs)), 0, np.pi)
    with torch.no_grad():
        p_vqc = float(torch.sigmoid(vqc(torch.tensor(xq, dtype=torch.float64))).item())

    p_ens = (p_rf + p_xgb + p_vqc) / 3          # equal-weight soft voting, as in the notebook
    return jsonify(
        random_forest=p_rf, xgboost=p_xgb, quantum_vqc=p_vqc,
        ensemble=p_ens, is_fraud=bool(p_ens >= 0.5))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
