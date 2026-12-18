"""Optional local reproduction of the original AWS experiments; no AWS calls.
The original experiments are preserved verbatim in experiments/. Only S3 I/O and
run selection are adapted here; no original cloud evidence is overwritten.
"""
from pathlib import Path
import hashlib, io, os, re, shutil, sys, types
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reproduction' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
STORE = OUT / 'local-store'
STORE.mkdir(parents=True)
source = ROOT / 'data' / 'five_minute_workload.csv'
expected = '112403f856579237d56a0f094449af7aae1f70fef47ae69ea35fb9d72e68d72d'
if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
    raise ValueError('Dataset does not match archived AWS experiment')
key = STORE / 'processed/azure-functions-2019/five_minute_workload.csv'
key.parent.mkdir(parents=True); shutil.copyfile(source, key)

class LocalS3:
    def get_object(self, Bucket, Key):
        return {'Body': io.BytesIO((STORE / Key).read_bytes()), 'VersionId': None}
    def upload_file(self, Filename, Bucket, Key):
        dst = STORE / Key; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(Filename, dst)
    def download_file(self, Bucket, Key, Filename):
        shutil.copyfile(STORE / Key, Filename)

class LocalSession:
    def __init__(self, region_name=None): pass
    def client(self, name):
        if name != 's3': raise ValueError('Offline S3 adapter only')
        return LocalS3()
    def get_credentials(self): return types.SimpleNamespace(method='local-reproduction-no-aws')

mock = types.ModuleType('boto3'); mock.Session = LocalSession
sys.modules['boto3'] = mock
for name in ['train_forecast.py', 'simulate_scaling.py', 'requirements-lock.txt']:
    shutil.copyfile(ROOT / 'experiments' / name, OUT / name)
os.chdir(OUT)

def run(name, forecast_run=None):
    path = OUT / name
    script = path.read_text()
    if forecast_run is not None:
        script, count = re.subn(r'FORECAST_RUN = "[^"]+"', f'FORECAST_RUN = "{forecast_run}"', script, count=1)
        if count != 1: raise RuntimeError('Forecast run constant was not found')
    script = script.replace('completed on AWS EC2', 'completed locally (no AWS calls)')
    ns = {'__name__': '__main__', '__file__': str(path)}
    exec(compile(script, str(path), 'exec'), ns)
    return ns

print('LOCAL REPRODUCTION — original model and simulation logic; filesystem S3 adapter')
forecast = run('train_forecast.py')
scale = run('simulate_scaling.py', forecast['run_id'])
print('Local output:', OUT)
print('Forecast:', forecast['run_id'], 'Scaling:', scale['RUN_ID'])
print('Original AWS results remain unchanged under results/.')
