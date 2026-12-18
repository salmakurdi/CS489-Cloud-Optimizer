# Reproduce the original AWS experiments

These commands target the pre-existing CS489 project infrastructure; use a permitted IAM role (training instance role or equivalent least-privilege S3 access) and the Stockholm region. Do not use root access keys. New-account deployments require equivalent resources and consistent edits to the hard-coded bucket/region/forecast run ID in original scripts. The original scripts are retained for evidence.

## 1. Compute and environment

Original EC2: Ubuntu 24.04, instance type t3.small, 20 GiB encrypted gp3 EBS. Use SSH restricted to authorized IP, or an approved access mechanism. Python 3.12, pinned packages in `experiments/requirements-lock.txt`. Ensure several GB of free disk for extracted raw dataset, dependencies and outputs. Transfer the repository to the instance by an approved method, then use:

```bash
cd experiments
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
export AWS_DEFAULT_REGION=eu-north-1
aws sts get-caller-identity
```

## 2. Preprocess the raw dataset (optional if using existing processed S3 dataset)

```bash
mkdir -p data/azure-functions-2019/extracted
aws s3 cp s3://cs489-cloud-optimizer-234457/raw/azure-functions-2019/azurefunctions2019.tar.xz data/azure-functions-2019/azurefunctions2019.tar.xz
sha256sum data/azure-functions-2019/azurefunctions2019.tar.xz
tar -xJf data/azure-functions-2019/azurefunctions2019.tar.xz -C data/azure-functions-2019/extracted
find data/azure-functions-2019/extracted -name 'invocations_per_function_md.anon.d01.csv'
# Ensure all 14 invocation CSV files are directly inside extracted/ before running.
python preprocess_workload.py
```

The script validates the archive hash, filters HTTP rows, aggregates counts and uploads to the original `processed/azure-functions-2019/` and `results/azure-functions-2019/` paths. This writes newer S3 object versions; use a dedicated bucket and edited copies of scripts if preserving existing dataset versions exactly. Public source and citation are in `data/ATTRIBUTION.md`.

## 3. Cloud forecasting

From `experiments/`, with the environment active and authorized S3 access:

```bash
python train_forecast.py
```

The model selection and evaluation creates `runs/forecast_<timestamp>/` and uploads `processed/`, `models/` and `results/` subfolders to S3. The original archived run is `forecast_20261218T123403_162392Z`; original source version and SHA are in `results/forecast/run_metadata.json`. A new run has a new ID. Use printed run ID when reproducing scaling.

## 4. Scaling simulation

Original script references archived forecast run by default. To rerun the original simulation, use:

```bash
python simulate_scaling.py
```

To compare against a newly trained run, work in a copy of the experiment directory and edit its `FORECAST_RUN` constant to the exact new ID before running. The simulation writes new results and does not call the Auto Scaling API. Archived simulation run `scaling_20261218T125029_783017Z`; results preserved in `results/scaling`.

## 5. Application model and deployment package

Retrieve the original model from S3; load only trusted model artifacts (joblib deserialization executes pickle code).

```bash
cd ../application
aws s3 cp s3://cs489-cloud-optimizer-234457/models/forecast_20261218T123403_162392Z/selected_forecast.joblib .
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
gunicorn --no-control-socket --workers 2 --bind 127.0.0.1:8000 app:app
```

In a separate shell: `curl http://127.0.0.1:8000/healthz`. For the original Docker build, retrieve and checksum-verify the actual deployment tarball from the `deployment/app-v1` S3 path; it includes the model and wheelhouse that the Dockerfile requires. Copy the repo Dockerfile into the extracted directory and run `docker build --platform linux/amd64 -t cs489-cloud-optimizer:v1 .`. This repository does not include the wheelhouse or binary model; the model can also be regenerated using the training experiment.

## 6. Infrastructure templates

Three templates reflect the deployed CloudFormation stacks. Core template/import manifest manages the exact six imported resources and requires original resource IDs; it is not a complete standalone network deployment. Storage policy and dashboard stack templates deploy only their named resources. Do not blindly re-execute import or create a second policy on the live bucket. Original configuration drift result: IN_SYNC, six resources. ASG configuration, scaling activities and task definition are under `results/live/`. Additional manually configured networking, launch template, load balancer, alarms, roles and container settings are summarized in `DEPLOYMENT.md`.
