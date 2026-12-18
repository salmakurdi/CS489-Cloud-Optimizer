import hashlib
import json
import socket
import time
from pathlib import Path
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUCKET = "cs489-cloud-optimizer-234457"
REGION = "eu-north-1"

SOURCE_DIR = Path("data/azure-functions-2019")
EXTRACTED = SOURCE_DIR / "extracted"
OUTPUT = Path("workload")

OUTPUT.mkdir(exist_ok=True)

MINUTE_COLUMNS = [str(i) for i in range(1, 1441)]

EXPECTED_HASH = (
    "aff8b3ca7240a41a109e4ee598e0a96e"
    "45fcb92e7b8395ac19cb3748cd260d89"
)

start = time.perf_counter()

print("=" * 60)
print("CS489 REAL WORKLOAD PREPROCESSING")
print("Host:", socket.gethostname())
print("=" * 60)

# Verify source integrity
archive = SOURCE_DIR / "azurefunctions2019.tar.xz"

with archive.open("rb") as f:
    actual_hash = hashlib.file_digest(f, "sha256").hexdigest()

if actual_hash != EXPECTED_HASH:
    raise ValueError("Source archive checksum mismatch")

print("Source checksum verified")

# Verify all 14 daily files
files = [
    EXTRACTED / f"invocations_per_function_md.anon.d{day:02}.csv"
    for day in range(1, 15)
]

if not all(file.exists() for file in files):
    raise FileNotFoundError("One or more daily files are missing")

print("All 14 daily files found")

daily_records = []
minute_records = []

# Process each file in batches to limit memory usage
for day, file in enumerate(files, start=1):

    daily_counts = np.zeros(1440, dtype=np.int64)

    total_rows = 0
    http_rows = 0

    chunks = pd.read_csv(
        file,
        usecols=["Trigger"] + MINUTE_COLUMNS,
        dtype={column: "float64" for column in MINUTE_COLUMNS},
        chunksize=500
    )

    for chunk in chunks:

        total_rows += len(chunk)

        http = chunk[
            chunk["Trigger"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("http")
        ]

        http_rows += len(http)

        counts = http[MINUTE_COLUMNS].to_numpy()

        # Validate the count data
        if not np.isfinite(counts).all():
            raise ValueError(f"Non-finite HTTP counts on day {day}")

        if (counts < 0).any():
            raise ValueError(f"Negative counts on day {day}")

        if not np.equal(counts, np.floor(counts)).all():
            raise ValueError(f"Non-integer counts on day {day}")

        daily_counts += counts.sum(
            axis=0, dtype=np.int64
        )

    if http_rows == 0:
        raise ValueError(f"No HTTP function rows on day {day}")

    daily_records.append({
        "day": day,
        "total_function_rows": total_rows,
        "http_function_rows": http_rows,
        "total_http_invocations": int(daily_counts.sum())
    })

    minute_records.append(pd.DataFrame({
        "day": day,
        "minute_of_day": np.arange(1440),
        "minute_index": np.arange(1440) + (day - 1) * 1440,
        "http_invocations": daily_counts
    }))

    print(
        f"Day {day:02} | "
        f"Functions: {total_rows:,} | "
        f"HTTP rows: {http_rows:,} | "
        f"Invocations: {daily_counts.sum():,}",
        flush=True
    )

# Combine all fourteen days
minute_data = pd.concat(
    minute_records, ignore_index=True
)

assert len(minute_data) == 20160
assert minute_data["minute_index"].is_unique

# Convert to five-minute intervals
minute_data["interval_index"] = (
    minute_data["minute_index"] // 5
)

workload = minute_data.groupby(
    "interval_index", as_index=False
).agg(
    request_count=("http_invocations", "sum"),
    minute_count=("http_invocations", "size")
)

assert workload["minute_count"].eq(5).all()

workload = workload.drop(columns="minute_count")
workload["day"] = workload["interval_index"] // 288 + 1
workload["minute_of_day"] = (
    workload["interval_index"] % 288
) * 5

assert len(workload) == 4032

assert (
    workload["request_count"].sum()
    == minute_data["http_invocations"].sum()
)

# Save processed datasets
minute_data.to_csv(
    OUTPUT / "minute_workload.csv", index=False
)

workload.to_csv(
    OUTPUT / "five_minute_workload.csv", index=False
)

pd.DataFrame(daily_records).to_csv(
    OUTPUT / "daily_summary.csv", index=False
)

# Generate a workload visualization
plt.figure(figsize=(14, 5))

plt.plot(
    workload["interval_index"] / 288,
    workload["request_count"],
    color="#3679B5",
    linewidth=0.8
)

plt.title("Azure Functions 2019 - HTTP Workload")
plt.xlabel("Elapsed days")
plt.ylabel("HTTP invocations per 5 minutes")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "workload_overview.png",
    dpi=200
)

plt.close()

# Preserve reproducibility metadata
metadata = {
    "source": "Microsoft Azure Functions Dataset 2019",
    "source_url": (
        "https://github.com/Azure/AzurePublicDataset/"
        "blob/master/AzureFunctionsDataset2019.md"
    ),
    "archive_sha256": actual_hash,
    "trigger_filter": "http",
    "aggregation": "Sum across HTTP functions and time intervals",
    "batch_size": 500,
    "days": 14,
    "minute_observations": len(minute_data),
    "five_minute_observations": len(workload),
    "total_invocations": int(workload["request_count"].sum()),
    "minimum": int(workload["request_count"].min()),
    "maximum": int(workload["request_count"].max()),
    "mean": float(workload["request_count"].mean()),
    "processing_seconds": time.perf_counter() - start,
    "hostname": socket.gethostname(),
    "region": REGION,
    "processed_at": datetime.now(timezone.utc).isoformat()
}

(OUTPUT / "preprocessing_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

# Upload all artifacts to S3
s3 = boto3.client("s3", region_name=REGION)

for filename in [
    "minute_workload.csv",
    "five_minute_workload.csv",
    "daily_summary.csv"
]:
    s3.upload_file(
        str(OUTPUT / filename),
        BUCKET,
        f"processed/azure-functions-2019/{filename}"
    )
    print("Uploaded:", filename)

for filename in [
    "workload_overview.png",
    "preprocessing_metadata.json"
]:
    s3.upload_file(
        str(OUTPUT / filename),
        BUCKET,
        f"results/azure-functions-2019/{filename}"
    )
    print("Uploaded:", filename)

s3.upload_file(
    "preprocess_workload.py",
    BUCKET,
    "results/azure-functions-2019/preprocess_workload.py"
)

print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY")
print(json.dumps(metadata, indent=2))
print("\nFive-minute dataset preview:")
print(workload.head())
print("\nSUCCESS: Workload preprocessing completed on AWS EC2")
print("=" * 60)
