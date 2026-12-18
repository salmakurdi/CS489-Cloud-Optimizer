"""Compare a completed local rerun with archived cloud results; ignore timing."""
from pathlib import Path
import sys, json
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
run_dir = Path(sys.argv[1]) if len(sys.argv)>1 else max((ROOT/'reproduction').iterdir(), key=lambda p:p.name)
forecast = next((run_dir/'runs').glob('forecast_*'))
scale = next((run_dir/'runs').glob('scaling_*'))
cols=['MAE','RMSE','R2','WAPE_percent']
a=pd.read_csv(ROOT/'results/forecast/test_metrics.csv').set_index('Model'); b=pd.read_csv(forecast/'results/test_metrics.csv').set_index('Model')
c=pd.read_csv(ROOT/'results/scaling/scaling_metrics.csv').set_index('Strategy'); d=pd.read_csv(scale/'scaling_metrics.csv').set_index('Strategy')
assert set(a.index)==set(b.index) and set(c.index)==set(d.index)
forecast_delta=(a[cols]-b[cols]).abs().max().to_dict()
scaling_delta=(c-d).abs().max().to_dict()
print(json.dumps({'forecast_max_absolute_delta':forecast_delta,'scaling_max_absolute_delta':scaling_delta},indent=2))
