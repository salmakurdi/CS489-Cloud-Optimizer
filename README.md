# AI-Based Cloud Cost Optimization with Predictive Auto-Scaling

**CS489 Cloud Computing — MSA University** | Supervisor: Dr. Rabab Nabawy

**Salma Mohamed (234457)** · **Lojain Ali (237005)**

A cloud-deployed machine learning prototype forecasting five-minute historical HTTP invocation demand and using it to recommend EC2 capacity. This repository preserves the original AWS experiment scripts and result files. A separate local reproduction tool makes the forecasting and scaling experiments runnable without AWS credentials.

![AWS architecture](architecture/AWS_Architecture.webp)

## Repository layout

| Directory | Contents |
|---|---|
| `application/` | Original Flask/Gunicorn source, dependency constraints and multi-stage Dockerfile |
| `experiments/` | Original EC2 preprocessing, forecasting, scaling scripts and pinned requirements |
| `data/` | Aggregated workload and daily statistics, with attribution |
| `results/` | Original AWS forecasts, simulation outputs, metrics, charts, scaling history and ECS/Lambda evidence |
| `infrastructure/` | Real CloudFormation templates, import manifest, resource drift results and Lambda validator |
| `architecture/` | Editable draw.io architecture and exported preview |
| `tools/` | Optional offline reproduction adapter |
| `docs/` | AWS reproduction, configuration and live demo instructions |

## Dataset and method

Microsoft Azure Functions Trace 2019 (14 days). Original raw archive SHA-256 is pinned in `experiments/preprocess_workload.py`. Filter HTTP triggers, sum minute counts across functions, aggregate each five minutes (4,032 observations). Lag and past-only rolling features lose the first 288 observations. Chronological split: days 2–9 train (2,304), days 10–11 validation (576), days 12–14 test (864). Select on validation MAE, then refit on train + validation; evaluate rolling one-step forecasts with actual observed past data. Seed 42. RF: 200 estimators, depth 12, minimum leaf 4, one worker. See [dataset attribution](data/ATTRIBUTION.md).

## Original experimental results (AWS EC2)

| Forecast | MAE | RMSE | R² | WAPE |
|---|---:|---:|---:|---:|
| Persistence | 15,814.92 | 20,135.01 | 0.8075 | 2.40% |
| Moving average | 13,194.24 | 17,475.36 | 0.8550 | 2.00% |
| Seasonal naive | 27,195.52 | 37,291.03 | 0.3396 | 4.13% |
| Random Forest | 10,229.13 | 13,279.66 | 0.9163 | 1.55% |

![Forecast comparison](results/forecast/forecast_comparison.png)

| Scaling simulation, 72 h | Instance-hours | Utilization | Actions | Unserved | Estimated compute reduction vs static |
|---|---:|---:|---:|---:|---:|
| Static | 288.00 | 59.87% | 0 | 0% | 0% |
| Reactive (lag-1 demand) | 219.67 | 78.50% | 24 | 0% | 23.73% |
| Predictive (RF) | 219.92 | 78.41% | 18 | 0% | 23.64% |

![Scaling comparison](results/scaling/scaling_comparison.png)

RF reduced MAE 35.32% vs persistence; predictive reduced scaling actions 25% relative to reactive while using slightly more simulated compute. The capacity value 275,164.88 invocations/5 min is an abstract calibration, not measured EC2 throughput. Simulated cost reductions assume identical linear compute price and immediate capacity changes, excluding startup delays, queueing, storage and networking costs. They are not billed dollar savings.

## Reproduce without AWS credentials

Requires Python 3.12. From repository root (Linux/macOS/CloudShell or Windows Git Bash with the appropriate venv activation command):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements-lock.txt
python tools/reproduce_local.py
```

Windows PowerShell: `.venv\Scripts\Activate.ps1` instead of `source`. The offline adapter runs the original forecast and simulation code using a temporary filesystem-backed storage adapter in `reproduction/`, not AWS. It uses the archived dataset checksum and newly generated forecast run ID. No cloud modification or cloud credentials are needed. The only logic changes at run time are local S3 I/O, run ID selection and the success message. Original AWS metrics in `results/` are untouched. Timing and numerical results may vary with library versions and hardware. Pin the original environment for the closest comparison.

## Reproduce on AWS

Follow [AWS setup and experiment commands](docs/AWS_REPRODUCTION.md). This is the actual cloud workflow: preprocess on EC2, save dataset to S3, train and evaluate on EC2, upload models and results, run the scaling simulation, then separately test the deployed load-balanced API. The raw archive and deployed model are in the project S3 bucket. Running cloud commands may incur charges; use an authorized account and do not copy private credentials into the repository. The supplied template import manifest references the original account and is intended for existing resources only, not a new-account one-click deployment.

## Deployment and live demo

The deployed application serves HTTP endpoints `/`, `/healthz`, `/features`, `/work`, `POST /predict` via Application Load Balancer → two private EC2 instances. Live reactive test: 7,200/7,200 successes and capacity changes 2→3→4→3→2. Separately, a manually initiated prediction replay requested desired capacity 2→3 and verified three healthy targets before restoring normal capacity; it was not continuous autonomous forecasting. Fargate test task was stopped after health and log verification; Lambda validates recommended scaling in read-only mode. See [deployment and evidence](docs/DEPLOYMENT.md).

## Security and limitations

Use IAM instance roles, private S3 with encryption and versioning, restricted VPC/security groups, encrypted EBS, restricted SSH, and S3 client HTTPS enforcement. The demonstration ALB uses restricted HTTP rather than publicly trusted HTTPS. Organization SCP blocked the attempt to create an IAM group; individual IAM users were not created. The infrastructure templates cover imported VPC/subnets/S3, bucket policy and dashboard; other resources were built manually/through CLI. No claim of a complete one-click stack. Keep repository private for course assessment because archived configurations contain account-specific resource identifiers. No access keys, passwords or private SSH keys should be committed.

## Independent reproducibility check

An offline rerun was completed with Python 3.12.16, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0. Despite the different local versions, all four forecasting accuracy metrics for every model and all reported scaling metrics matched the archived AWS values exactly (maximum absolute differences 0). Timing measurements were excluded. This is a separate local verification, not additional cloud evidence. See `results/local_reproduction_verification.json`; after rerunning, execute `python tools/compare_results.py` to compare your newly generated results.
