## Контекст

```bash
kubectl config use-context docker-desktop
kubectl config current-context
```

## Окружение

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-mlops.txt
```

## DVC

```bash
.venv/bin/dvc remote list
.venv/bin/dvc repro
.venv/bin/dvc status
.venv/bin/dvc push
.venv/bin/dvc metrics show
.venv/bin/python scripts/evaluate.py
```

## Docker

```bash
docker build -t mi-mortality-api:1.0.1 -f Dockerfile .
docker build -t mi-mlflow:latest -f Dockerfile.mlflow .
```

## Деплой

```bash
kubectl apply -f k8s/

kubectl -n mi-mortality rollout status deployment/mlflow           --timeout=120s
kubectl -n mi-mortality rollout status deployment/mi-mortality-api --timeout=120s
kubectl -n mi-mortality rollout status deployment/prometheus       --timeout=120s
kubectl -n mi-mortality rollout status deployment/grafana          --timeout=120s

kubectl -n mi-mortality get pods,svc,pvc
```

## Port-forward

```bash
pkill -f 'port-forward svc/(mlflow|mi-mortality-api|prometheus|grafana)' || true

kubectl -n mi-mortality port-forward svc/mlflow           15000:5000 >/tmp/pf-mlflow.log 2>&1 &
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000 >/tmp/pf-api.log    2>&1 &
kubectl -n mi-mortality port-forward svc/prometheus       19090:9090 >/tmp/pf-prom.log   2>&1 &
kubectl -n mi-mortality port-forward svc/grafana          13000:3000 >/tmp/pf-graf.log   2>&1 &
```

## Доступность

```bash
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/model/info
curl -s http://127.0.0.1:15000/health
curl -s http://127.0.0.1:19090/-/ready
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:13000/api/health
```

## MLflow

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/train.py \
  --run-name voting_soft_final_hw1 \
  --registered-model-name mi_mortality_voting \
  --metrics-out reports/train_metrics.json

MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/run_experiments.py

.venv/bin/python - <<'PY'
import warnings; warnings.filterwarnings("ignore")
from mlflow import MlflowClient
c = MlflowClient(tracking_uri="http://127.0.0.1:15000")
v = max(c.search_model_versions("name='mi_mortality_voting'"), key=lambda v: int(v.version))
c.set_registered_model_alias("mi_mortality_voting", "champion", v.version)
print("champion ->", v.version)
PY

.venv/bin/dvc repro
.venv/bin/dvc status

MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python - <<'PY'
import warnings; warnings.filterwarnings("ignore")
import mlflow, mlflow.pyfunc, pandas as pd
from mlflow import MlflowClient
c = MlflowClient(tracking_uri="http://127.0.0.1:15000")
print("champion:", c.get_model_version_by_alias("mi_mortality_voting", "champion").version)
m = mlflow.pyfunc.load_model("models:/mi_mortality_voting@champion")
print(m.predict(pd.read_csv("artifacts/reference_train.csv").head(2)).values.tolist())
PY
```

## API

```bash
curl -s -X POST http://127.0.0.1:18000/predict \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"demo-1","features":{"AGE":60,"SEX":1,"K_BLOOD":5.0,"STENOK_AN":2,"DLIT_AG":1}}'

curl -s -X POST http://127.0.0.1:18000/feedback \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"demo-1","true_label":0,"comment":"smoke"}'

curl -s http://127.0.0.1:18000/metrics

curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:18000/predict \
  -H 'Content-Type: application/json' -d '{"features":{"UNKNOWN_FEATURE":1}}'
```

## Prometheus

```bash
curl -s http://127.0.0.1:19090/api/v1/targets
curl -s http://127.0.0.1:19090/api/v1/rules
curl -s http://127.0.0.1:19090/api/v1/alerts
curl -s 'http://127.0.0.1:19090/api/v1/query?query=mi_drift_detected'
```

## Grafana

```bash
curl -s -u admin:admin http://127.0.0.1:13000/api/dashboards/uid/mi-mortality-service \
  | .venv/bin/python -c "import json,sys; d=json.load(sys.stdin)['dashboard']; print(d['title'], len(d['panels']))"
```

## Дрейф

```bash
.venv/bin/python - <<'PY'
import random, requests, pandas as pd

api = "http://127.0.0.1:18000"
ref = pd.read_csv("artifacts/reference_train.csv").astype(float).to_dict("records")
rng = random.Random(2026)

def send(row, rid):
    features = {k: float(v) for k, v in row.items()
                if k not in ("pulse_pressure", "ast_alt_ratio") and pd.notna(v)}
    r = requests.post(f"{api}/predict", json={"features": features, "request_id": rid}, timeout=15)
    r.raise_for_status()
    return int(r.json()["prediction"])

logged = []
for i, row in enumerate(rng.sample(ref, 100)):
    rid = f"mini-normal-{i}"
    logged.append((rid, send(row, rid)))

for i in range(100):
    row = dict(rng.choice(ref))
    row.update(AGE=82.0 + (i % 8), S_AD_ORIT=205.0, D_AD_ORIT=120.0, K_BLOOD=7.3,
               ROE=115.0, AST_BLOOD=2300.0, ALT_BLOOD=850.0, SEX=0.0)
    rid = f"mini-drift-{i}"
    logged.append((rid, send(row, rid)))

for rid, pred in logged:
    requests.post(f"{api}/feedback",
                  json={"request_id": rid, "true_label": pred, "comment": "mini"},
                  timeout=15).raise_for_status()

print(requests.get(f"{api}/drift/summary", timeout=15).json())
PY

curl -s http://127.0.0.1:18000/metrics | grep -E '^(mi_drift_detected|mi_drift_window_rows|mi_feedback_labeled_total|mi_feedback_f1) '
sleep 65
curl -s http://127.0.0.1:19090/api/v1/alerts
```

## Сброс

```bash
pod=$(kubectl -n mi-mortality get pod -l app=mi-mortality-api -o jsonpath='{.items[0].metadata.name}')
kubectl -n mi-mortality exec "$pod" -- sh -c ': > /data/predictions.jsonl; : > /data/feedback.jsonl'
kubectl -n mi-mortality rollout restart deployment/mi-mortality-api
kubectl -n mi-mortality rollout status deployment/mi-mortality-api
pkill -f 'port-forward svc/mi-mortality-api' || true
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000 >/tmp/pf-api.log 2>&1 &
```

## Логи

```bash
pod=$(kubectl -n mi-mortality get pod -l app=mi-mortality-api -o jsonpath='{.items[0].metadata.name}')
kubectl -n mi-mortality exec "$pod" -- wc -l /data/predictions.jsonl /data/feedback.jsonl
kubectl -n mi-mortality logs deploy/mi-mortality-api --tail=20
```

## Переобучение

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/retrain.py \
  --reason "mini check" \
  --model-out /tmp/mi_candidate.joblib \
  --metrics-out /tmp/mi_retrain_metrics.json
```

## Стоп

```bash
pkill -f 'port-forward svc/(mlflow|mi-mortality-api|prometheus|grafana)' || true
kubectl delete -f k8s/
```
