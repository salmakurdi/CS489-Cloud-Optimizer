from flask import Flask, request, jsonify
from pathlib import Path
import socket
import math
import hashlib
import joblib
import pandas as pd

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16384

bundle = joblib.load(
    Path(__file__).parent / "selected_forecast.joblib"
)

model = bundle["model"]
features = list(bundle["features"])
model_name = bundle["model_name"]

@app.get("/")
def home():
    return jsonify({
        "project": "CS489 Cloud Optimizer",
        "service": "AI Workload Forecasting",
        "model": model_name,
        "hostname": socket.gethostname(),
        "status": "running"
    })

@app.get("/healthz")
def health():
    return jsonify({
        "status": "healthy",
        "hostname": socket.gethostname()
    })

@app.get("/features")
def required_features():
    return jsonify({
        "features": features,
        "model": model_name
    })

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "JSON object required"}), 400

    missing = [f for f in features if f not in data]

    if missing:
        return jsonify({"missing_features": missing}), 400

    try:
        values = [float(data[f]) for f in features]

        if not all(math.isfinite(v) for v in values):
            raise ValueError()

        df = pd.DataFrame([values], columns=features)

        prediction = max(0, float(model.predict(df)[0]))

        return jsonify({
            "predicted_invocations": round(prediction, 2),
            "forecast_interval_minutes": 5,
            "model": model_name,
            "hostname": socket.gethostname()
        })

    except (ValueError, TypeError, OverflowError):
        return jsonify({"error": "Invalid feature values"}), 400

@app.get("/work")
def work():
    # Bounded CPU workload for controlled load testing
    value = b"cs489-cloud-optimizer"

    for _ in range(25000):
        value = hashlib.sha256(value).digest()

    return jsonify({
        "status": "completed",
        "hostname": socket.gethostname()
    })

