import boto3
import json
import math

def lambda_handler(event, context):

    s3 = boto3.client("s3")
    autoscaling = boto3.client("autoscaling")

    obj = s3.get_object(
        Bucket="cs489-cloud-optimizer-234457",
        Key="results/live-predictive/scaling-decision.json"
    )

    decision = json.loads(obj["Body"].read())

    group = autoscaling.describe_auto_scaling_groups(
        AutoScalingGroupNames=["cs489-app-asg"]
    )["AutoScalingGroups"][0]

    prediction = float(decision["predicted_workload"])
    if not math.isfinite(prediction) or prediction < 0:
        raise ValueError("Invalid workload prediction")

    recommended = max(
        group["MinSize"],
        min(
            group["MaxSize"],
            math.ceil(prediction * 1.10 / 275164.88)
        )
    )

    current = group["DesiredCapacity"]

    action = (
        "SCALE_OUT" if recommended > current else
        "SCALE_IN" if recommended < current else
        "NO_CHANGE"
    )

    result = {
        "status": "SUCCESS",
        "mode": "historical_replay_dry_run",
        "model": decision["model"],
        "predicted_workload": prediction,
        "current_capacity": current,
        "recommended_capacity": recommended,
        "recommended_action": action,
        "infrastructure_modified": False
    }

    print(json.dumps(result))

    return result
