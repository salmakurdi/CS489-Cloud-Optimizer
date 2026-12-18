import json
import socket
from pathlib import Path
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# AWS configuration
BUCKET = "cs489-cloud-optimizer-234457"
REGION = "eu-north-1"
FORECAST_RUN = "forecast_20261218T123403_162392Z"

RUN_ID = "scaling_" + datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

MIN_INSTANCES = 2
MAX_INSTANCES = 5
HEADROOM = 1.10
INTERVAL_MINUTES = 5

session = boto3.Session(region_name=REGION)
s3 = session.client("s3")

output = Path("runs") / RUN_ID
output.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CS489 CLOUD COST OPTIMIZATION EXPERIMENT")
print("Host:", socket.gethostname())
print("Run ID:", RUN_ID)
print("Authentication:", session.get_credentials().method)
print("=" * 65)

# Retrieve previously generated cloud datasets
def download_csv(key, filename):
    destination = output / filename
    s3.download_file(BUCKET, key, str(destination))
    return pd.read_csv(destination)

train = download_csv(
    f"processed/{FORECAST_RUN}/train.csv",
    "train.csv"
)

validation = download_csv(
    f"processed/{FORECAST_RUN}/validation.csv",
    "validation.csv"
)

test = download_csv(
    f"results/{FORECAST_RUN}/test_predictions.csv",
    "test_predictions.csv"
).sort_values("interval_index").reset_index(drop=True)

assert len(test) == 864
assert test["interval_index"].is_unique
assert test["day"].isin([12, 13, 14]).all()

# Capacity calibration using development data only
development = pd.concat(
    [train, validation],
    ignore_index=True
)

reference_demand = float(
    development["request_count"].quantile(0.95)
)

capacity_per_instance = reference_demand / 3

def required_instances(demand):
    required = np.ceil(
        np.asarray(demand) * HEADROOM
        / capacity_per_instance
    )

    return np.clip(
        required,
        MIN_INSTANCES,
        MAX_INSTANCES
    ).astype(int)

# Fixed capacity based on peak validation demand
static_count = int(
    required_instances(
        validation["request_count"].max()
    )
)

actual = test["request_count"].to_numpy(dtype=float)

strategies = {
    "Static": np.full(len(test), static_count),
    "Reactive": required_instances(test["Persistence"]),
    "Predictive": required_instances(test["Random_Forest"])
}

print("\nEXPERIMENT CONFIGURATION")
print("Testing observations:", len(test))
print("Interval minutes:", INTERVAL_MINUTES)
print("Minimum instances:", MIN_INSTANCES)
print("Maximum instances:", MAX_INSTANCES)
print("Safety headroom:", HEADROOM)
print("Static instances:", static_count)
print(
    "Simulated capacity per instance:",
    round(capacity_per_instance, 2)
)

results = []
timeline = test[
    ["interval_index", "day", "minute_of_day", "request_count"]
].copy()

for name, instances in strategies.items():

    capacity = instances * capacity_per_instance

    served = np.minimum(actual, capacity)

    unserved = np.maximum(actual - capacity, 0)

    unused = np.maximum(capacity - actual, 0)

    instance_hours = (
        instances.sum() * INTERVAL_MINUTES / 60
    )

    utilization = (
        served.sum() / capacity.sum() * 100
    )

    unserved_pct = (
        unserved.sum() / actual.sum() * 100
    )

    unused_pct = (
        unused.sum() / capacity.sum() * 100
    )

    changes = np.diff(instances)

    results.append({
        "Strategy": name,
        "Instance_Hours": instance_hours,
        "Average_Instances": instances.mean(),
        "Utilization_Percent": utilization,
        "Unserved_Workload_Percent": unserved_pct,
        "Unused_Capacity_Percent": unused_pct,
        "Underprovisioned_Intervals": int(
            (unserved > 0).sum()
        ),
        "Scaling_Actions": int(
            np.count_nonzero(changes)
        ),
        "Scale_Out_Actions": int(
            (changes > 0).sum()
        ),
        "Scale_In_Actions": int(
            (changes < 0).sum()
        )
    })

    timeline[f"{name}_Instances"] = instances
    timeline[f"{name}_Capacity"] = capacity
    timeline[f"{name}_Unserved"] = unserved

metrics = pd.DataFrame(results)

static_hours = metrics.loc[
    metrics["Strategy"] == "Static",
    "Instance_Hours"
].iloc[0]

metrics["Compute_Cost_Reduction_vs_Static_Percent"] = (
    (static_hours - metrics["Instance_Hours"])
    / static_hours * 100
)

print("\n" + "=" * 65)
print("FINAL AUTO-SCALING EXPERIMENT RESULTS")
print("=" * 65)
print(metrics.round(4).to_string(index=False))

metrics.to_csv(
    output / "scaling_metrics.csv",
    index=False
)

timeline.to_csv(
    output / "scaling_timeline.csv",
    index=False
)

# Visualization 1: provisioned capacity over time
x = np.arange(len(test)) * INTERVAL_MINUTES / 60

fig, axes = plt.subplots(
    2, 1,
    figsize=(15, 9),
    sharex=True
)

axes[0].plot(
    x, actual,
    color="black",
    label="Actual workload",
    linewidth=1
)

colors = {
    "Static": "#64748b",
    "Reactive": "#d97706",
    "Predictive": "#16a34a"
}

for name in strategies:
    axes[0].step(
        x,
        timeline[f"{name}_Capacity"],
        where="post",
        label=name,
        color=colors[name],
        alpha=0.8
    )

    axes[1].step(
        x,
        timeline[f"{name}_Instances"],
        where="post",
        label=name,
        color=colors[name]
    )

axes[0].set_ylabel("Invocations per 5 minutes")
axes[0].set_title("Workload and Simulated Provisioned Capacity")
axes[0].legend()
axes[0].grid(alpha=0.2)

axes[1].set_ylabel("Simulated instances")
axes[1].set_xlabel("Elapsed test hours")
axes[1].set_yticks(range(MIN_INSTANCES, MAX_INSTANCES + 1))
axes[1].legend()
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.savefig(output / "scaling_timeline.png", dpi=180)
plt.close()

# Visualization 2: strategy performance comparison
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

comparisons = [
    ("Instance_Hours", "Simulated Instance-Hours"),
    ("Utilization_Percent", "Resource Utilization (%)"),
    ("Unserved_Workload_Percent", "Unserved Workload (%)"),
    ("Compute_Cost_Reduction_vs_Static_Percent",
     "Estimated Compute Cost Reduction (%)")
]

for ax, (column, title) in zip(
    axes.flatten(), comparisons
):
    bars = ax.bar(
        metrics["Strategy"],
        metrics[column],
        color=[colors[n] for n in metrics["Strategy"]]
    )

    ax.set_title(title)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(output / "scaling_comparison.png", dpi=180)
plt.close()

# Reproducibility metadata
metadata = {
    "run_id": RUN_ID,
    "forecast_run": FORECAST_RUN,
    "hostname": socket.gethostname(),
    "region": REGION,
    "credential_method": session.get_credentials().method,
    "test_observations": len(test),
    "min_instances": MIN_INSTANCES,
    "max_instances": MAX_INSTANCES,
    "interval_minutes": INTERVAL_MINUTES,
    "headroom": HEADROOM,
    "static_instances": static_count,
    "capacity_per_instance": capacity_per_instance,
    "capacity_calibration": "Development 95th percentile divided by 3",
    "static_calibration": "Peak validation demand with headroom",
    "assumptions": [
        "Abstract instance capacity, not measured EC2 throughput",
        "Capacity changes are assumed effective for the target interval",
        "Identical linear compute price per instance-hour",
        "No queueing, startup delays, storage or network costs",
        "Historical trace replay, not actual served AWS traffic"
    ],
    "executed_at": datetime.now(timezone.utc).isoformat()
}

with open(
    output / "scaling_metadata.json", "w"
) as f:
    json.dump(metadata, f, indent=2)

# Upload experimental artifacts to Amazon S3
print("\nUPLOADING EXPERIMENTAL ARTIFACTS")

for filename in [
    "scaling_metrics.csv",
    "scaling_timeline.csv",
    "scaling_timeline.png",
    "scaling_comparison.png",
    "scaling_metadata.json"
]:
    key = f"results/{RUN_ID}/{filename}"

    s3.upload_file(
        str(output / filename),
        BUCKET,
        key
    )

    print("Uploaded:", key)

s3.upload_file(
    "simulate_scaling.py",
    BUCKET,
    f"results/{RUN_ID}/simulate_scaling.py"
)

print("\nExperiment folder:", RUN_ID)
print("SUCCESS: Auto-scaling simulation completed on AWS EC2")
print("=" * 65)
