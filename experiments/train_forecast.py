import hashlib
import io
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BUCKET = "cs489-cloud-optimizer-234457"
REGION = "eu-north-1"
SOURCE_KEY = (
    "processed/azure-functions-2019/"
    "five_minute_workload.csv"
)
SEED = 42

run_id = datetime.now(timezone.utc).strftime(
    "forecast_%Y%m%dT%H%M%S_%fZ"
)

output = Path("runs") / run_id

for folder in ["processed", "models", "results"]:
    (output / folder).mkdir(
        parents=True, exist_ok=True
    )

session = boto3.Session(region_name=REGION)
s3 = session.client("s3")

print("=" * 60)
print("CS489 PREDICTIVE WORKLOAD FORECASTING")
print("Host:", socket.gethostname())
print("Run ID:", run_id)
print("Authentication:", session.get_credentials().method)
print("=" * 60)

# Retrieve processed data from S3
response = s3.get_object(
    Bucket=BUCKET,
    Key=SOURCE_KEY
)

raw = response["Body"].read()
source_hash = hashlib.sha256(raw).hexdigest()

df = pd.read_csv(io.BytesIO(raw))

df = df.sort_values("interval_index").reset_index(drop=True)

assert len(df) == 4032
assert np.array_equal(
    df["interval_index"].to_numpy(),
    np.arange(4032)
)
assert np.isfinite(df["request_count"]).all()
assert df["request_count"].ge(0).all()

print("Processed dataset shape:", df.shape)

# Historical lag features
LAGS = [1, 2, 3, 6, 12, 24, 288]

for lag in LAGS:
    df[f"lag_{lag}"] = df["request_count"].shift(lag)

# Rolling statistics use only past observations
past = df["request_count"].shift(1)

for window in [3, 6, 12]:
    df[f"rolling_mean_{window}"] = (
        past.rolling(window).mean()
    )

df["rolling_std_12"] = past.rolling(12).std()

# Time-of-day encoding
angle = 2 * np.pi * df["minute_of_day"] / 1440

df["time_sin"] = np.sin(angle)
df["time_cos"] = np.cos(angle)

FEATURES = (
    [f"lag_{lag}" for lag in LAGS]
    + ["rolling_mean_3",
       "rolling_mean_6",
       "rolling_mean_12",
       "rolling_std_12",
       "time_sin",
       "time_cos"]
)

TARGET = "request_count"

data = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

# Chronological split
train = data[data["day"] <= 9].copy()

validation = data[
    data["day"].between(10, 11)
].copy()

test = data[data["day"] >= 12].copy()

print("\nChronological split")
print("Training:", len(train), "samples")
print("Validation:", len(validation), "samples")
print("Testing:", len(test), "samples")

assert not train.empty
assert not validation.empty
assert not test.empty

for name, frame in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:
    frame.to_csv(
        output / "processed" / f"{name}.csv",
        index=False
    )

MODEL_NAMES = [
    "Persistence",
    "Moving_Average",
    "Seasonal_Naive",
    "Random_Forest"
]

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 4,
    "random_state": SEED,
    "n_jobs": 1
}

def fit_model(name, training_data):

    start = time.perf_counter()

    if name == "Random_Forest":
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(
            training_data[FEATURES],
            training_data[TARGET]
        )
    else:
        model = None

    elapsed = time.perf_counter() - start

    return model, elapsed

def predict(name, model, frame):

    if name == "Persistence":
        pred = frame["lag_1"].to_numpy()

    elif name == "Moving_Average":
        pred = frame["rolling_mean_6"].to_numpy()

    elif name == "Seasonal_Naive":
        pred = frame["lag_288"].to_numpy()

    elif name == "Random_Forest":
        pred = model.predict(frame[FEATURES])

    else:
        raise ValueError("Unknown model")

    return np.maximum(pred, 0)

def evaluate(name, model, frame, training_seconds):

    actual = frame[TARGET].to_numpy()

    start = time.perf_counter()
    predicted = predict(name, model, frame)
    inference_seconds = time.perf_counter() - start

    result = {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "WAPE_percent": (
            np.abs(actual - predicted).sum()
            / np.abs(actual).sum() * 100
        ),
        "Training_Time_s": training_seconds,
        "Inference_Time_s": inference_seconds
    }

    return result, predicted

# Stage 1: validation-based selection
validation_results = []

for name in MODEL_NAMES:

    print("\nValidating:", name, flush=True)

    model, elapsed = fit_model(name, train)

    metrics, _ = evaluate(
        name, model, validation, elapsed
    )

    validation_results.append(metrics)

validation_metrics = pd.DataFrame(validation_results)

best_name = validation_metrics.loc[
    validation_metrics["MAE"].idxmin(), "Model"
]

validation_metrics.to_csv(
    output / "results/validation_metrics.csv",
    index=False
)

print("\nVALIDATION COMPARISON")
print(validation_metrics.to_string(index=False))

print("\nSelected forecasting model:", best_name)

# Stage 2: refit on training + validation
development = pd.concat(
    [train, validation], ignore_index=True
)

test_results = []

test_predictions = test[
    ["interval_index", "day", "minute_of_day", TARGET]
].copy()

final_models = {}

for name in MODEL_NAMES:

    print("\nFinal evaluation:", name, flush=True)

    model, elapsed = fit_model(name, development)

    metrics, predictions = evaluate(
        name, model, test, elapsed
    )

    test_results.append(metrics)
    test_predictions[name] = predictions
    final_models[name] = model

test_metrics = pd.DataFrame(test_results)

test_metrics.to_csv(
    output / "results/test_metrics.csv",
    index=False
)

test_predictions.to_csv(
    output / "results/test_predictions.csv",
    index=False
)

# Save Random Forest and selected model bundle
joblib.dump(
    final_models["Random_Forest"],
    output / "models/Random_Forest.joblib",
    compress=3
)

bundle = {
    "model_name": best_name,
    "model": final_models[best_name],
    "features": FEATURES,
    "target": TARGET,
    "interval_minutes": 5,
    "lags": LAGS,
    "moving_average_window": 6
}

joblib.dump(
    bundle,
    output / "models/selected_forecast.joblib",
    compress=3
)

# Forecasting comparison chart
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, column, title in zip(
    axes,
    ["MAE", "RMSE"],
    ["Mean Absolute Error", "Root Mean Squared Error"]
):
    ax.bar(
        test_metrics["Model"],
        test_metrics[column],
        color=["#8796a5", "#4d92cc", "#e6a23c", "#43a66a"]
    )
    ax.set_title(title)
    ax.set_ylabel("Invocations per 5 minutes")
    ax.tick_params(axis="x", rotation=25)

fig.tight_layout()

fig.savefig(
    output / "results/forecast_comparison.png",
    dpi=200
)

plt.close(fig)

# Actual versus predicted workload on held-out data
plt.figure(figsize=(15, 5))

plt.plot(
    test_predictions["interval_index"] / 288,
    test_predictions[TARGET],
    label="Actual workload",
    linewidth=1.2,
    color="#303030"
)

plt.plot(
    test_predictions["interval_index"] / 288,
    test_predictions[best_name],
    label=f"Selected: {best_name}",
    linewidth=1,
    color="#43a66a",
    alpha=0.85
)

plt.xlabel("Elapsed days")
plt.ylabel("Invocations per 5 minutes")
plt.title("Held-out workload forecasting: days 12-14")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    output / "results/actual_vs_forecast.png",
    dpi=200
)

plt.close()

# Save experiment provenance
metadata = {
    "run_id": run_id,
    "region": REGION,
    "hostname": socket.gethostname(),
    "source_key": SOURCE_KEY,
    "source_version_id": response.get("VersionId"),
    "source_sha256": source_hash,
    "random_seed": SEED,
    "forecast_horizon_minutes": 5,
    "train_samples": len(train),
    "validation_samples": len(validation),
    "test_samples": len(test),
    "features": FEATURES,
    "selection_metric": "Validation MAE",
    "selected_model": best_name,
    "random_forest_parameters": RF_PARAMS,
    "evaluation": "Rolling one-step forecasts using observed past workload"
}

(output / "results/run_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

# Upload experiment artifacts to S3
for folder in ["processed", "models", "results"]:

    for file in (output / folder).iterdir():

        key = f"{folder}/{run_id}/{file.name}"

        s3.upload_file(
            str(file), BUCKET, key
        )

        print("Uploaded:", key)

for filename in [
    "train_forecast.py",
    "requirements-lock.txt"
]:
    s3.upload_file(
        filename,
        BUCKET,
        f"results/{run_id}/{filename}"
    )

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print(test_metrics.to_string(index=False))
print("\nSelected model:", best_name)
print("Experiment folder:", run_id)
print("SUCCESS: Forecasting training completed on AWS EC2")
print("=" * 60)
