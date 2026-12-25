# MI Mortality MLOps — ДЗ 2

Сервис прогнозирования летального исхода при инфаркте миокарда на базе модели из `hw1.ipynb`:
финальные метрики, DVC-пайплайн, MLflow (эксперименты + реестр моделей), Docker-образ, развёртывание в
Kubernetes, мониторинг (Prometheus + Grafana: логи предсказаний, задержки, ошибки, дрейф
данных, обратная связь) и сценарий переобучения.

## Архитектура

```
                    ┌──────────────────────────── Kubernetes namespace: mi-mortality ───────────────────────────┐
                    │                                                                                           │
  клиент ──HTTP────▶│  Service mi-mortality-api (NodePort 30800)                                                │
                    │  Deployment mi-mortality-api (образ mi-mortality-api:1.0.1)                               │
                    │    FastAPI: /predict, /predict/batch, /feedback, /drift/summary, /metrics, /health       │
                    │    ├─ модель models/mi_mortality_model.joblib (Voting soft, threshold 0.5)                │
                    │    ├─ JSONL-логи  ──▶ PVC model-data-pvc (/data/predictions.jsonl, /data/feedback.jsonl)   │
                    │    └─ /metrics   ──▶ scrape Prometheus (5s)                                               │
                    │                                                                                           │
                    │  Prometheus (NodePort 30909) ──▶ правила алертов (дрейф, ошибки, задержка, feedback F1)   │
                    │  Grafana    (NodePort 30900) ──▶ дашборд "MI Mortality Service Monitoring" (20 панелей)   │
                    │  MLflow     (NodePort 30500) ──▶ SQLite + артефакты на PVC mlflow-pvc                      │
                    └───────────────────────────────────────────────────────────────────────────────────────────┘
                                  ▲                                                     ▲
                    DVC-пайплайн (data → model → metrics)            scripts/retrain.py + export_feedback_dataset.py
                    локальный remote ../dvc_remote                    (MLflow-эксперимент mi_mortality_retraining)
```

## Финальная модель и метрики

- Модель: `VotingClassifier(voting="soft")` из LogReg + XGBoost + LightGBM + HistGB с лучшими
  параметрами из ДЗ 1.
- Порог классификации: `0.5`.
- Признаки: 109 (107 исходных + 2 производных `pulse_pressure`, `ast_alt_ratio`), target `death = (LET_IS > 0)`.
- Hold-out тест: 340 строк, 54 positive.
- SHA-256 production-модели:
  `bc1dde0fd081f0aeecf2a7c6c861b9831fe55eccbf8f7bbf61f8d0456d2cb01e`.

| Метрика | Значение |
|---|---:|
| F1 | 0.5957446808510638 |
| ROC-AUC | 0.8974358974358975 |
| PR-AUC | 0.7095629701247432 |
| Accuracy | 0.888235294117647 |
| Precision | 0.7 |
| Recall | 0.5185185185185185 |

Метрики зафиксированы в `reports/final_metrics.json` / `reports/final_metrics.csv`; `scripts/evaluate.py`
проверяет совпадение с метаданными (`matches_metadata_threshold_0.5: true`).

## Структура проекта

```
app/                         FastAPI-сервис (main.py, model_service.py)
src/mi_mortality/            общий пайплайн: data, model, metrics, reference, drift, mlflow_wrapper
scripts/
  build_reference.py         reference-статистика для API и дрейфа (DVC stage prepare)
  train.py                   обучение финальной модели, MLflow logging + pyfunc + registered model
  evaluate.py                фиксация финальных метрик (DVC stage evaluate)
  run_experiments.py         6 кандидатов + Voting soft с логированием в MLflow
  retrain.py                 переобучение с quality gate, feedback-CSV, MLflow, promote
  export_feedback_dataset.py сборка размеченного CSV из логов /predict и /feedback
artifacts/                   hw1_metadata.json, reference_stats.json, reference_train.csv
models/                      production-модель и метаданные
reports/                     финальные метрики, train/retrain отчёты, графики
k8s/                         манифесты namespace, PVC, MLflow, API, Prometheus, Grafana
monitoring/grafana_dashboard.json  исходник дашборда (дублируется в ConfigMap k8s/51-grafana-dashboard.yaml)
Dockerfile                   образ API (python:3.13-slim + libgomp1 + requirements-serve.txt)
Dockerfile.mlflow            образ MLflow server (mlflow 3.18.2)
dvc.yaml / dvc.lock          DVC-пайплайн (prepare → train → evaluate)
```

## Подготовка окружения

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-mlops.txt
```

Для запуска только API/Docker достаточно `requirements-serve.txt`.

## DVC

DVC инициализирован с `--no-scm` (каталог не является git-репозиторием), remote — локальный
`../dvc_remote` (`.dvc/config`).

```bash
.venv/bin/dvc remote list          # local -> ../dvc_remote
.venv/bin/dvc repro                # prepare -> train -> evaluate
.venv/bin/dvc status               # Data and pipelines are up to date.
.venv/bin/dvc push                 # отправить кэш в ../dvc_remote
.venv/bin/dvc metrics show         # reports/train_metrics.json, reports/final_metrics.*
.venv/bin/python scripts/evaluate.py
```


Стадии (`dvc.yaml`):

1. `prepare` → `artifacts/reference_stats.json`, `artifacts/reference_train.csv`.
2. `train` (`scripts/train.py --no-mlflow`) → `models/mi_mortality_model.joblib`,
   `models/mi_mortality_metadata.json`, `reports/train_metrics.json`.
3. `evaluate` → `reports/final_metrics.json`, `reports/final_metrics.csv`.

Под DVC также взяты исходные данные `data/raw/mi/MI.data` и графики `reports/figures/`
(`*.dvc` файлы). Логи и feedback (`data/logs/`, `data/feedback/`) исключены через `.dvcignore`.

## Полный запуск после перезапуска / сброса Docker Desktop

Docker Desktop Kubernetes хранит namespace/PVC/образы внутри своего кластера: после его пересоздания
нужно заново применить манифесты.

```bash

kubectl config get-contexts
kubectl config use-context docker-desktop


docker build -t mi-mortality-api:1.0.1 -f Dockerfile .
docker build -t mi-mlflow:latest -f Dockerfile.mlflow .


kubectl apply -f k8s/
kubectl -n mi-mortality rollout status deployment/mlflow --timeout=120s
kubectl -n mi-mortality rollout status deployment/mi-mortality-api --timeout=120s
kubectl -n mi-mortality rollout status deployment/prometheus --timeout=120s
kubectl -n mi-mortality rollout status deployment/grafana --timeout=120s


kubectl -n mi-mortality port-forward svc/mlflow          15000:5000 &
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000 &
kubectl -n mi-mortality port-forward svc/prometheus      19090:9090 &
kubectl -n mi-mortality port-forward svc/grafana         13000:3000 &

# Если PVC новый, то заново заполнить MLflow
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/train.py \
  --run-name voting_soft_final_hw1 --registered-model-name mi_mortality_voting \
  --metrics-out reports/train_metrics.json
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/run_experiments.py

.venv/bin/python - <<'PY'
import os, warnings
warnings.filterwarnings('ignore'); os.environ['MLFLOW_DISABLE_AGENT_HINT'] = '1'
from mlflow import MlflowClient
c = MlflowClient(tracking_uri="http://127.0.0.1:15000")
v = sorted(c.search_model_versions("name='mi_mortality_voting'"), key=lambda v: int(v.version))[-1]
c.set_registered_model_alias("mi_mortality_voting", "champion", v.version)
print("champion ->", v.version)
PY


curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:15000/health
curl -s http://127.0.0.1:19090/-/ready
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:13000/api/health
```

После MLflow-логирования `reports/train_metrics.json` содержит дополнительные поля, и DVC может
считать его изменённым; `.venv/bin/dvc repro` возвращает канонический файл стадии `train`.
Проверка переобучения (`retrain.py`) и сбор feedback.
Пошаговая инструкция запуска и проверки всего стека.

## MLflow

В кластере развёрнут MLflow server (`k8s/10-mlflow.yaml`): backend store SQLite `/mlflow/mlflow.db`,
артефакты `/mlflow/artifacts`, всё на PVC `mlflow-pvc`.

```bash
kubectl -n mi-mortality port-forward svc/mlflow 15000:5000
# UI: http://127.0.0.1:15000
```

Эксперименты и зарегистрированная модель:

- `mi_mortality` — финальная модель (`scripts/train.py`): параметры компонентов, test/CV-метрики,
  артефакты `joblib_model`, `metadata`, `metrics` и `pyfunc`-модель (`JoblibVotingModel` +
  `code_paths=src/mi_mortality`, загружается без ручного `PYTHONPATH`).
- `mi_mortality_experiments` — 6 кандидатов и Voting soft (`scripts/run_experiments.py`),
  сравнение сохранено в `reports/experiments_mlflow_runs.json`.
- `mi_mortality_retraining` — запуски `scripts/retrain.py` (новые/базовые метрики, gate, feedback-строки,
  артефакт кандидата).
- Registered model `mi_mortality_voting`: в текущем (пересозданном) кластере активна версия 1 в
  статусе `READY`, алиас `champion` указывает на неё. Повторный запуск `scripts/train.py` создаёт
  следующую версию. Загрузка:

```python
import mlflow, mlflow.pyfunc
mlflow.set_tracking_uri("http://127.0.0.1:15000")
model = mlflow.pyfunc.load_model("models:/mi_mortality_voting@champion")
```

Логирование финальной модели (важно передать `--metrics-out reports/train_metrics.json`, чтобы не
перезаписать `reports/final_metrics.json` путём без MLflow):

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/train.py \
  --run-name voting_soft_final_hw1 \
  --registered-model-name mi_mortality_voting \
  --metrics-out reports/train_metrics.json

MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/run_experiments.py
```

## Контейнеры

```bash
# API
docker build -t mi-mortality-api:1.0.1 -f Dockerfile .

# MLflow server
docker build -t mi-mlflow:latest -f Dockerfile.mlflow .
```

`Dockerfile` ставит `libgomp1` (нужен LightGBM/XGBoost), зависимости из `requirements-serve.txt`,
запускает `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

## Развёртывание в Kubernetes (Docker Desktop)

```bash
kubectl config get-contexts
kubectl apply -f k8s/
kubectl -n mi-mortality get pods,svc,pvc
kubectl -n mi-mortality rollout status deployment/mi-mortality-api
kubectl -n mi-mortality rollout status deployment/mlflow
kubectl -n mi-mortality rollout status deployment/prometheus
kubectl -n mi-mortality rollout status deployment/grafana
```

| Компонент | Deployment/Service | NodePort | Примечание |
|---|---|---|---|
| API | `mi-mortality-api` | 30800 → 8000 | PVC `model-data-pvc` → `/data` |
| MLflow | `mlflow` | 30500 → 5000 | PVC `mlflow-pvc` → `/mlflow` |
| Prometheus | `prometheus` | 30909 → 9090 | `emptyDir`, конфиг и алерты в ConfigMap |
| Grafana | `grafana` | 30900 → 3000 | admin/admin, дашборд и datasource через provisioning |

Для локального доступа используются port-forward:

```bash
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000
kubectl -n mi-mortality port-forward svc/mlflow          15000:5000
kubectl -n mi-mortality port-forward svc/prometheus      19090:9090
kubectl -n mi-mortality port-forward svc/grafana         13000:3000
```

## API

Базовый URL при port-forward: `http://127.0.0.1:18000` (Swagger: `/docs`).

![alt text](pics/image-3.png)

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | статус, версия модели, порог, размер окна дрейфа |
| GET | `/model/info` | SHA модели, порог, метрики теста, пороги дрейфа |
| POST | `/predict` | предсказание по `features` (необязательный `request_id`) |
| POST | `/predict/batch` | батч до 200 элементов (`{\"items\": [{\"features\": {...}}, ...]}`) |
| POST | `/feedback` | истинная метка `true_label` (0/1) для `request_id` |
| GET | `/drift/summary` | текущий дрейф: PSI/KS по признакам, top-15, флаги |
| GET | `/metrics` | метрики Prometheus |

Особенности `/predict`:

- `features` — JSON-объект с исходными признаками; регистр имён важен (`AGE`, `K_BLOOD`, ...).
  Неизвестный признак или нечисловое значение → `422`.
- Пропущенные признаки заполняются train-медианами/модами из `artifacts/reference_stats.json`.
- Производные признаки считаются автоматически: `pulse_pressure = S_AD_ORIT - D_AD_ORIT`,
  `ast_alt_ratio = AST_BLOOD / ALT_BLOOD`.
- Ответ: `request_id`, `timestamp`, `prediction` (0/1, `probability >= 0.5`), `probability`,
  `threshold`, `model_name`, `model_version`, `latency_ms`.

Пример:

```bash
curl -s -X POST http://127.0.0.1:18000/predict \
  -H 'Content-Type: application/json' \
  -d '{
        "request_id": "demo-1",
        "features": {"AGE": 60, "SEX": 1, "K_BLOOD": 5.0, "STENOK_AN": 2, "DLIT_AG": 1}
      }'
```

![alt text](pics/image-4.png)

```bash
curl -s -X POST http://127.0.0.1:18000/feedback \
  -H 'Content-Type: application/json' \
  -d '{"request_id": "demo-1", "true_label": 0, "comment": "demo"}'
```

![alt text](pics/image-5.png)

```bash
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/model/info
curl -s http://127.0.0.1:18000/drift/summary
curl -s http://127.0.0.1:18000/metrics
```

Логи:

- stdout пода (JSON-строки на каждое предсказание и feedback): `kubectl -n mi-mortality logs deploy/mi-mortality-api`.
- JSONL в PVC: `/data/predictions.jsonl` (request_id, prediction, probability, latency_ms, features)
  и `/data/feedback.jsonl` (request_id, true_label, prediction, comment).
- `/feedback` сопоставляет `request_id` с последним предсказанием в памяти (до 5000 записей) и
  обновляет скользящие `mi_feedback_f1`, `mi_feedback_accuracy` (окно до 200 меток).

## Мониторинг

### Prometheus

Scrape каждые 5 c: `mi-mortality-api:8000/metrics` (+ сам Prometheus). Проверка:

```bash
curl -s http://127.0.0.1:19090/api/v1/targets
curl -s http://127.0.0.1:19090/api/v1/alerts
curl -s http://127.0.0.1:19090/api/v1/rules
```

Ключевые метрики:

- HTTP: `mi_requests_total{method,endpoint,status}`, `mi_request_duration_seconds`,
  `mi_requests_in_progress`.
- Модель: `mi_predictions_total{prediction}`, `mi_prediction_probability`,
  `mi_prediction_errors_total`, `mi_model_loaded`.
- Дрейф: `mi_drift_detected`, `mi_drift_max_psi`, `mi_drifted_features_count`,
  `mi_drift_moderate_features_count`, `mi_drifted_features_share`, `mi_drift_window_rows`,
  `mi_drift_last_update_timestamp_seconds`.
- Обратная связь: `mi_feedback_total{true_label}`, `mi_feedback_matched_total`, `mi_feedback_f1`,
  `mi_feedback_accuracy`, `mi_feedback_labeled_total`, `mi_feedback_f1_baseline`.

![alt text](pics/image-1.png)

Алерты (`k8s/30-prometheus-config.yaml`):

| Alert | Условие | `for` | Retrain candidate |
|---|---|---|---|
| `MIMortalityAPIDown` | `up{job="mi-mortality-api"} == 0` | 30s | — |
| `MIMortalityHighErrorRate` | доля 5xx > 5% за 2m | 1m | — |
| `MIMortalityHighLatencyP95` | p95 `/predict` > 0.5 s | 2m | — |
| `MIMortalityDataDriftDetected` | `mi_drift_detected == 1` и окно ≥ 100 | 1m | да |
| `MIMortalityHighMaxPSI` | `mi_drift_max_psi > 0.25` | 1m | да |
| `MIMortalityLowFeedbackF1` | ≥ 100 размеченных меток и `mi_feedback_f1 < 0.5457` (baseline 0.5957 − 0.05) | 5m | да |

![alt text](pics/image-2.png)

### Grafana

- URL: `http://127.0.0.1:13000`, логин `admin` / `admin`.
- Datasource `Prometheus` (`http://prometheus:9090`) и дашборд `MI Mortality Service Monitoring`
  (uid `mi-mortality-service`, 20 панелей) монтируются из ConfigMap.
- Панели: API up, доля ошибок 5xx, RPS по статусам, квантили задержки, ошибки модели,
  распределение предсказаний и вероятностей, счётчики feedback, дрейф (detected, max PSI, окно,
  количество дрейфующих признаков), скользящий F1 на feedback против baseline, число размеченных
  меток, блок с условиями переобучения.

![alt text](pics/image.png)

***Все составляющие домашней работы запускаются на локальной машине – график выглядит равно т.к. ноутбук иногда уходил в сон.

### Дрейф данных

Реализован в `src/mi_mortality/drift.py` (Evidently 0.7.23 несовместима с pandas 3.1.2):

- Reference — подготовленное train-представление (`artifacts/reference_train.csv`, без NaN);
  скользящее окно последних 200 предсказаний, расчёт со 100 строк (`DRIFT_MIN_WINDOW`).
- Числовые признаки: PSI по 5 бинам + KS (`scipy.stats.ks_2samp`).
- Категориальные: редкие категории (<2%) объединяются в `__other__`, `1`/`1.0`/`"1.0"` — один ключ,
  аддитивное сглаживание Jeffreys (alpha=0.5), NaN — отдельная категория.
- Пороги: major PSI ≥ 0.25, moderate PSI ≥ 0.10, доля moderate ≥ 0.20;
  `drift_detected = (major_count > 0) or (moderate_share >= 0.20)`.

### Условия переобучения

Переобучение запускается при любом из условий:

1. **Дрейф данных**: `mi_drift_detected == 1` при окне ≥ 100 (алерты `MIMortalityDataDriftDetected`,
   `MIMortalityHighMaxPSI`).
2. **Падение качества на feedback**: ≥ 100 размеченных меток в окне (до 200) и `mi_feedback_f1 < 0.5457`
   (baseline − 0.05; алерт `MIMortalityLowFeedbackF1`).
3. **Инцидент с сервисом**: доля 5xx > 5% за 1m или p95 `/predict` > 0.5 s за 2m — сначала разбор
   инцидента; переобучение только если причина связана с моделью/данными.

Quality gate кандидата: падение F1 ≤ 0.02 и ROC-AUC ≤ 0.01 относительно baseline; иначе кандидат
отклоняется, production-модель не меняется. Сценарий проверен на двух прогонах
(`reports/retrain_metrics_rejected_feedback.json` — rejected, `reports/retrain_metrics.json` — accepted).

### Сценарий обновления модели

1. **Триггер.** Сработал один из алертов `MIMortalityDataDriftDetected`, `MIMortalityHighMaxPSI`
   (`mi_drift_detected == 1`, окно ≥ 100) или `MIMortalityLowFeedbackF1` (`mi_feedback_f1 < 0.5457`
   при ≥ 100 размеченных метках). Проверяем `/drift/summary`, логи и Grafana; убеждаемся, что
   причина связана с данными/качеством модели, а не с инфраструктурой.

2. **Сбор обратной связи.** Забираем JSONL с PVC (не из `kubectl logs`) и собираем обучающий CSV:

```bash
pod=$(kubectl -n mi-mortality get pod -l app=mi-mortality-api -o jsonpath='{.items[0].metadata.name}')
mkdir -p data/logs data/feedback
kubectl -n mi-mortality exec "$pod" -- cat /data/predictions.jsonl > data/logs/predictions.jsonl
kubectl -n mi-mortality exec "$pod" -- cat /data/feedback.jsonl    > data/logs/feedback.jsonl

.venv/bin/python scripts/export_feedback_dataset.py \
  --predictions-log data/logs/predictions.jsonl \
  --feedback-log data/logs/feedback.jsonl \
  --out data/feedback/retrain_feedback.csv
```

3. **Переобучение без promotion.** Feedback-строки добавляются только в train,
   тест остаётся исходным hold-out:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/retrain.py \
  --feedback-csv data/feedback/retrain_feedback.csv \
  --reason "drift/feedback $(date -u +%F)" \
  --metrics-out reports/retrain_metrics.json
```

   Смотрим отчёт:

```bash
.venv/bin/python -c "import json; r=json.load(open('reports/retrain_metrics.json')); print('accepted=', r['accepted'], 'promoted=', r['promoted'], 'feedback_rows=', r['extra_feedback_rows'], 'new=', r['new_metrics'], 'gate=', r['gate'])"
```

   Gate: `F1_new >= F1_baseline - 0.02` и `ROC-AUC_new >= ROC-AUC_baseline - 0.01`
   (`--max-f1-drop`, `--max-roc-auc-drop`). При `accepted: false` production-модель не меняется —
   кандидат остаётся для анализа, нужно накопить более репрезентативный feedback или пересмотреть
   данные/параметры.

4. **Бэкап и promotion.** Только при `accepted: true`: сохраняем текущие production-файлы и
   повторяем запуск с `--promote` (скрипт копирует кандидата в production и обновляет метаданные,
   включая `production_model_sha256`, `metrics_test_threshold_0.5` и блок `retrained`):

```bash
mkdir -p models/backup
cp -p models/mi_mortality_model.joblib models/backup/mi_mortality_model_pre_retrain.joblib
cp -p models/mi_mortality_metadata.json models/backup/mi_mortality_metadata_pre_retrain.json

MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/retrain.py \
  --feedback-csv data/feedback/retrain_feedback.csv \
  --reason "drift/feedback $(date -u +%F)" \
  --promote \
  --metrics-out reports/retrain_metrics.json
```

   Run и артефакт кандидата логируются в MLflow-эксперимент `mi_mortality_retraining`. Сам
   `retrain.py` не создаёт новую версию registered model (это отдельный ручной шаг при
   необходимости).

5. **Проверка новой production-модели.**

```bash
.venv/bin/python scripts/evaluate.py --out reports/retrain_eval.json --csv-out reports/retrain_eval.csv
.venv/bin/python - <<'PY'
import hashlib, json
from pathlib import Path
print("model sha256:", hashlib.sha256(Path("models/mi_mortality_model.joblib").read_bytes()).hexdigest())
m = json.loads(Path("models/mi_mortality_metadata.json").read_text())
print("meta sha256:", m.get("production_model_sha256"))
print("metrics:", m.get("metrics_test_threshold_0.5"))
PY
```

   `evaluate.py` должен подтвердить совпадение с обновлёнными метаданными, SHA модели — совпасть с
   `production_model_sha256`. **После promotion не запускать `dvc repro`**, пока `dvc.yaml` не
   обновлён под feedback-датасет: стадия `train` обучает на `MI.data` и перезапишет production.

6. **Сборка нового образа.** Docker Desktop Kubernetes кэширует образ по тегу, поэтому тег
   обязательно новый (например `1.0.2`):

```bash
docker build -t mi-mortality-api:1.0.2 -f Dockerfile .
```

   В `k8s/20-model-api.yaml` заменить `image: mi-mortality-api:1.0.1` на
   `image: mi-mortality-api:1.0.2` и применить:

```bash
kubectl apply -f k8s/20-model-api.yaml
kubectl -n mi-mortality rollout status deployment/mi-mortality-api --timeout=120s
```

7. **Smoke-проверка после rollout.** Под перезапускается, старый port-forward умирает; запускаем
   заново и проверяем:

```bash
pkill -f 'port-forward svc/mi-mortality-api' || true
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000 >/tmp/pf-api.log 2>&1 &

curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/model/info
curl -s -X POST http://127.0.0.1:18000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": {"AGE": 60, "SEX": 1, "K_BLOOD": 5.0}}'
```

   В `/model/info` `model_sha256` должен соответствовать новой production-модели. In-memory окно
   дрейфа и feedback очищаются при рестарте пода; JSONL на PVC сохраняются.

8. **Откат.**

   - Плохой релиз образа (ошибки/деградация после `apply`):

```bash
kubectl -n mi-mortality rollout undo deployment/mi-mortality-api
kubectl -n mi-mortality rollout status deployment/mi-mortality-api
kubectl -n mi-mortality rollout history deployment/mi-mortality-api
```

   - Плохая модель: восстановить `models/backup/mi_mortality_model_pre_retrain.joblib` и
     `models/backup/mi_mortality_metadata_pre_retrain.json`, пересобрать образ с новым тегом и
     раскатить. Эталонная production-модель ДЗ 1: SHA-256
     `bc1dde0fd081f0aeecf2a7c6c861b9831fe55eccbf8f7bbf61f8d0456d2cb01e`.

   - Откат алиаса MLflow на предыдущую зарегистрированную версию (если новая версия создавалась):

```python
from mlflow import MlflowClient
c = MlflowClient(tracking_uri="http://127.0.0.1:15000")
c.set_registered_model_alias("mi_mortality_voting", "champion", "1")
```

