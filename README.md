# MI Mortality MLOps – ДЗ 2

Сервис прогнозирует летальный исход при инфаркте миокарда. В основе модель из `hw1.ipynb`. В проекте собраны финальные метрики, DVC-пайплайн, MLflow, Docker-образ, развёртывание в Kubernetes и мониторинг. Есть логи предсказаний, задержки, ошибки, дрейф данных и обратная связь. Отдельно описан сценарий переобучения.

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

В основе лежит `VotingClassifier(voting="soft")`. В ансамбль входят LogReg, XGBoost, LightGBM и HistGB. Лучшие параметры взяты из ДЗ 1. Порог классификации равен `0.5`. Признаков 109, из них 107 исходных и 2 производных, `pulse_pressure` и `ast_alt_ratio`. Целевая переменная – `death = (LET_IS > 0)`. Hold-out тест содержит 340 строк, положительных случаев 54. SHA-256 production-модели – `bc1dde0fd081f0aeecf2a7c6c861b9831fe55eccbf8f7bbf61f8d0456d2cb01e`.

| Метрика | Значение |
|---|---:|
| F1 | 0.5957446808510638 |
| ROC-AUC | 0.8974358974358975 |
| PR-AUC | 0.7095629701247432 |
| Accuracy | 0.888235294117647 |
| Precision | 0.7 |
| Recall | 0.5185185185185185 |

Значения сохранены в `reports/final_metrics.json` и `reports/final_metrics.csv`. Скрипт `scripts/evaluate.py` сверяет их с метаданными. Флаг `matches_metadata_threshold_0.5` равен `true`.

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

Для запуска только API и Docker достаточно `requirements-serve.txt`.

## DVC

Репозиторий версионируется через Git. Remote DVC локальный, путь `../dvc_remote` прописан в `.dvc/config`. Git хранит код, `dvc.yaml`, `dvc.lock`, `.dvc/config` и `data/raw/mi/MI.data.dvc`. Данные и кэш лежат в DVC.

```bash
.venv/bin/dvc remote list          # local -> ../dvc_remote
.venv/bin/dvc repro                # prepare -> train -> evaluate
.venv/bin/dvc status               # Data and pipelines are up to date.
.venv/bin/dvc push                 # отправить кэш в ../dvc_remote
.venv/bin/dvc metrics show         # reports/train_metrics.json, reports/final_metrics.*
.venv/bin/python scripts/evaluate.py
```

Стадии пайплайна описаны в `dvc.yaml`.

1. `prepare` создаёт `artifacts/reference_stats.json` и `artifacts/reference_train.csv`.
2. `train` запускает `scripts/train.py --no-mlflow` и получает `models/mi_mortality_model.joblib`, `models/mi_mortality_metadata.json` и `reports/train_metrics.json`.
3. `evaluate` формирует `reports/final_metrics.json` и `reports/final_metrics.csv`.

Исходные данные `data/raw/mi/MI.data` и графики `reports/figures/` тоже взяты под DVC. Для них есть `*.dvc` файлы. Логи и feedback лежат в `data/logs/` и `data/feedback/`. Эти каталоги исключены через `.dvcignore`.

## Полный запуск после перезапуска или сброса Docker Desktop

Docker Desktop Kubernetes хранит namespace, PVC и образы внутри своего кластера. После пересоздания кластера манифесты нужно применить заново.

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

После запуска `scripts/train.py` с MLflow файл `reports/train_metrics.json` получает дополнительные поля. DVC может считать его изменённым. Команда `.venv/bin/dvc repro` возвращает канонический файл стадии `train`.

## MLflow

В кластере развёрнут MLflow server из `k8s/10-mlflow.yaml`. Backend store – SQLite в `/mlflow/mlflow.db`. Артефакты лежат в `/mlflow/artifacts`. Оба каталога размещены на PVC `mlflow-pvc`.

```bash
kubectl -n mi-mortality port-forward svc/mlflow 15000:5000
# UI: http://127.0.0.1:15000
```

Эксперименты и зарегистрированная модель.

- `mi_mortality` – финальная модель из `scripts/train.py`. В run пишутся параметры компонентов, test- и CV-метрики, артефакты `joblib_model`, `metadata`, `metrics` и pyfunc-модель `JoblibVotingModel`. Код модели лежит в `code_paths=src/mi_mortality`, поэтому pyfunc загружается без ручного `PYTHONPATH`.
- `mi_mortality_experiments` – 6 кандидатов и Voting soft из `scripts/run_experiments.py`. Сравнение сохранено в `reports/experiments_mlflow_runs.json`.
- `mi_mortality_retraining` – запуски `scripts/retrain.py`. В run пишутся новые и базовые метрики, gate, число feedback-строк и артефакт кандидата.

Зарегистрированная модель называется `mi_mortality_voting`. Актуальная версия в статусе `READY` назначается алиасом `champion`. Номер версии можно посмотреть в MLflow UI или через `MlflowClient`. Повторный запуск `scripts/train.py` создаст следующую версию. Загрузка выглядит так.

```python
import mlflow, mlflow.pyfunc
mlflow.set_tracking_uri("http://127.0.0.1:15000")
model = mlflow.pyfunc.load_model("models:/mi_mortality_voting@champion")
```

Финальную модель логируют так. Важно передать `--metrics-out reports/train_metrics.json`, иначе можно перезаписать `reports/final_metrics.json`.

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

`Dockerfile` устанавливает `libgomp1`, без него не работают LightGBM и XGBoost. Зависимости берутся из `requirements-serve.txt`. Процесс запускается командой `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

## Развёртывание в Kubernetes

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

Для локального доступа поднимают port-forward.

```bash
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000
kubectl -n mi-mortality port-forward svc/mlflow          15000:5000
kubectl -n mi-mortality port-forward svc/prometheus      19090:9090
kubectl -n mi-mortality port-forward svc/grafana         13000:3000
```

## API

Базовый URL при port-forward – `http://127.0.0.1:18000`. Swagger открыт на `/docs`.

![alt text](pics/image-3.png)

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | статус, версия модели, порог, размер окна дрейфа |
| GET | `/model/info` | SHA модели, порог, метрики теста, пороги дрейфа |
| POST | `/predict` | предсказание по `features` и необязательному `request_id` |
| POST | `/predict/batch` | батч до 200 элементов, формат `{"items": [{"features": {...}}, ...]}` |
| POST | `/feedback` | истинная метка `true_label` со значением 0 или 1 для `request_id` |
| GET | `/drift/summary` | текущий дрейф, PSI и KS по признакам, top-15, флаги |
| GET | `/metrics` | метрики Prometheus |

У `/predict` есть особенности.

- `features` – JSON-объект с исходными признаками. Регистр имён важен, например `AGE`, `K_BLOOD`. Неизвестный признак или нечисловое значение дают `422`.
- Пропущенные признаки заполняются train-медианами и модами из `artifacts/reference_stats.json`.
- Производные признаки считаются автоматически. `pulse_pressure = S_AD_ORIT - D_AD_ORIT`, `ast_alt_ratio = AST_BLOOD / ALT_BLOOD`.
- В ответ входят `request_id`, `timestamp`, `prediction` со значением 0 или 1, `probability`, `threshold`, `model_name`, `model_version` и `latency_ms`. Предсказание равно 1, когда `probability >= 0.5`.

Пример запроса.

```bash
curl -s -X POST http://127.0.0.1:18000/predict \
  -H 'Content-Type: application/json' \
  -d '{
        "request_id": "demo-1",
        "features": {"AGE": 60, "SEX": 1, "K_BLOOD": 5.0, "STENOK_AN": 2, "DLIT_AG": 1}
      }'
```

![alt text](pics/image-4.png)

Когда истинная метка становится известна, отправляют feedback.

```bash
curl -s -X POST http://127.0.0.1:18000/feedback \
  -H 'Content-Type: application/json' \
  -d '{"request_id": "demo-1", "true_label": 0, "comment": "demo"}'
```

![alt text](pics/image-5.png)

Остальные проверочные запросы.

```bash
curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/model/info
curl -s http://127.0.0.1:18000/drift/summary
curl -s http://127.0.0.1:18000/metrics
```

Логи собираются в двух местах.

- stdout пода. На каждое предсказание и feedback пишется JSON-строка, смотреть можно через `kubectl -n mi-mortality logs deploy/mi-mortality-api`.
- JSONL на PVC. `/data/predictions.jsonl` хранит `request_id`, `prediction`, `probability`, `latency_ms` и `features`. В `/data/feedback.jsonl` лежат `request_id`, `true_label`, `prediction` и `comment`.

`/feedback` сопоставляет `request_id` с последним предсказанием в памяти. Хранится до 5000 записей. Скользящие `mi_feedback_f1` и `mi_feedback_accuracy` считаются по окну до 200 меток.

## Мониторинг

### Prometheus

Prometheus опрашивает API каждые 5 c. Цель – `mi-mortality-api:8000/metrics`. Собственные метрики Prometheus тоже собирает. Проверка выглядит так.

```bash
curl -s http://127.0.0.1:19090/api/v1/targets
curl -s http://127.0.0.1:19090/api/v1/alerts
curl -s http://127.0.0.1:19090/api/v1/rules
```

Основные метрики сервиса.

- HTTP. Метрики `mi_requests_total{method,endpoint,status}`, `mi_request_duration_seconds`, `mi_requests_in_progress`.
- Модель. Метрики `mi_predictions_total{prediction}`, `mi_prediction_probability`, `mi_prediction_errors_total`, `mi_model_loaded`.
- Дрейф. Метрики `mi_drift_detected`, `mi_drift_max_psi`, `mi_drifted_features_count`, `mi_drift_moderate_features_count`, `mi_drifted_features_share`, `mi_drift_window_rows`, `mi_drift_last_update_timestamp_seconds`.
- Обратная связь. Метрики `mi_feedback_total{true_label}`, `mi_feedback_matched_total`, `mi_feedback_f1`, `mi_feedback_accuracy`, `mi_feedback_labeled_total`, `mi_feedback_f1_baseline`.

![alt text](pics/image-1.png)

Правила алертов лежат в `k8s/30-prometheus-config.yaml`.

| Alert | Условие | `for` | Retrain candidate |
|---|---|---|---|
| `MIMortalityAPIDown` | `up{job="mi-mortality-api"} == 0` | 30s | – |
| `MIMortalityHighErrorRate` | доля 5xx выше 5% за 2m | 1m | – |
| `MIMortalityHighLatencyP95` | p95 `/predict` выше 0.5 s | 2m | – |
| `MIMortalityDataDriftDetected` | `mi_drift_detected == 1` и окно не меньше 100 | 1m | да |
| `MIMortalityHighMaxPSI` | `mi_drift_max_psi > 0.25` | 1m | да |
| `MIMortalityLowFeedbackF1` | ≥ 100 размеченных меток и `mi_feedback_f1 < 0.5457`; baseline 0.5957 – 0.05 | 5m | да |

![alt text](pics/image-2.png)

### Grafana

UI открывается на `http://127.0.0.1:13000`, логин `admin`, пароль `admin`. Datasource `Prometheus` с адресом `http://prometheus:9090` и дашборд `MI Mortality Service Monitoring` с uid `mi-mortality-service` монтируются из ConfigMap. В дашборде 20 панелей.

На панелях видны доступность API, доля ошибок 5xx, RPS по статусам и квантили задержки. Есть ошибки модели, распределение предсказаний и вероятностей, счётчики feedback. Отдельный блок показывает дрейф – флаг detected, max PSI, окно и число дрейфующих признаков. Ещё есть скользящий F1 на feedback против baseline, число размеченных меток и условия переобучения.

![alt text](pics/image.png)

Все компоненты запущены на локальной машине. На графике есть ровные участки, потому что ноутбук иногда уходил в сон.

### Дрейф данных

Дрейф считается в `src/mi_mortality/drift.py`. Библиотека Evidently 0.7.23 несовместима с pandas 3.1.2, поэтому расчёт сделан свой.

- Reference – подготовленный train в `artifacts/reference_train.csv`, без NaN. Скользящее окно берёт последние 200 предсказаний. Расчёт стартует со 100 строк, это `DRIFT_MIN_WINDOW`.
- Числовые признаки. Считаются PSI по 5 бинам и KS через `scipy.stats.ks_2samp`.
- Категориальные признаки. Редкие категории с долей меньше 2% объединяются в `__other__`. Значения `1`, `1.0` и `"1.0"` считаются одним ключом. Используется аддитивное сглаживание Jeffreys с `alpha=0.5`. NaN вынесен в отдельную категорию.
- Пороги такие. Major PSI ≥ 0.25, moderate PSI ≥ 0.10. Если доля moderate достигает 0.20, это тоже дрейф. Флаг считается как `drift_detected = (major_count > 0) or (moderate_share >= 0.20)`.

### Условия переобучения

Переобучение запускают при одном из условий.

1. **Дрейф данных.** `mi_drift_detected == 1` при окне не меньше 100. Срабатывают алерты `MIMortalityDataDriftDetected` и `MIMortalityHighMaxPSI`.
2. **Падение качества на feedback.** В окне до 200 меток накоплено минимум 100 размеченных. При `mi_feedback_f1 < 0.5457` срабатывает алерт `MIMortalityLowFeedbackF1`. Порог равен baseline минус 0.05.
3. **Инцидент с сервисом.** Доля 5xx выше 5% за 1m или p95 `/predict` выше 0.5 s за 2m. Сначала разбирают инцидент. Переобучение нужно только тогда, когда причина связана с моделью или данными.

Кандидат проходит quality gate. Падение F1 должно быть не больше 0.02, падение ROC-AUC – не больше 0.01. Иначе кандидат отклоняется, production-модель остаётся прежней. Сценарий проверен на двух прогонах. Отчёт по отклонённому кандидату лежит в `reports/retrain_metrics_rejected_feedback.json`, по принятому – в `reports/retrain_metrics.json`.

### Сценарий обновления модели

1. **Триггер.** Сработал один из алертов `MIMortalityDataDriftDetected`, `MIMortalityHighMaxPSI` или `MIMortalityLowFeedbackF1`. Для дрейфа нужно `mi_drift_detected == 1` и окно не меньше 100. Для качества нужен `mi_feedback_f1 < 0.5457` при минимум 100 размеченных метках. Проверяют `/drift/summary`, логи и Grafana. Нужно убедиться, что причина связана с данными или качеством модели. Проблемы инфраструктуры переобучением не лечатся.

2. **Сбор обратной связи.** JSONL забирают с PVC. `kubectl logs` для этого не подходит. Затем собирают обучающий CSV.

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

3. **Переобучение без promotion.** Сначала проверяют кандидата. Feedback-строки добавляются только в train. Тест остаётся исходным hold-out из 340 строк.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/retrain.py \
  --feedback-csv data/feedback/retrain_feedback.csv \
  --reason "drift/feedback $(date -u +%F)" \
  --metrics-out reports/retrain_metrics.json
```

После запуска смотрят отчёт.

```bash
.venv/bin/python -c "import json; r=json.load(open('reports/retrain_metrics.json')); print('accepted=', r['accepted'], 'promoted=', r['promoted'], 'feedback_rows=', r['extra_feedback_rows'], 'new=', r['new_metrics'], 'gate=', r['gate'])"
```

Gate проверяет два условия. `F1_new >= F1_baseline - 0.02` и `ROC-AUC_new >= ROC-AUC_baseline - 0.01`. Пороги меняются флагами `--max-f1-drop` и `--max-roc-auc-drop`. Если `accepted` равен `false`, production-модель не меняется. Кандидат остаётся для анализа. Нужно накопить более репрезентативный feedback или пересмотреть данные и параметры.

4. **Бэкап и promotion.** Делают только при `accepted=true`. Сначала сохраняют текущие production-файлы.

```bash
mkdir -p models/backup
cp -p models/mi_mortality_model.joblib models/backup/mi_mortality_model_pre_retrain.joblib
cp -p models/mi_mortality_metadata.json models/backup/mi_mortality_metadata_pre_retrain.json
```

Потом повторяют запуск с `--promote`. Скрипт копирует кандидата в production и обновляет метаданные. Меняются `production_model_sha256`, `metrics_test_threshold_0.5` и блок `retrained`.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:15000 .venv/bin/python scripts/retrain.py \
  --feedback-csv data/feedback/retrain_feedback.csv \
  --reason "drift/feedback $(date -u +%F)" \
  --promote \
  --metrics-out reports/retrain_metrics.json
```

Run и артефакт кандидата попадают в MLflow-эксперимент `mi_mortality_retraining`. Новую версию registered model `retrain.py` не создаёт. Для этого нужен отдельный ручной шаг.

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

`evaluate.py` должен подтвердить совпадение с обновлёнными метаданными. SHA модели должен совпасть с `production_model_sha256`. После promotion нельзя запускать `dvc repro`, пока `dvc.yaml` не обновлён под feedback-датасет. Стадия `train` обучает на `MI.data` и перезапишет production.

6. **Сборка нового образа.** Docker Desktop Kubernetes кэширует образ по тегу. Поэтому тег обязательно новый, например `1.0.2`.

```bash
docker build -t mi-mortality-api:1.0.2 -f Dockerfile .
```

В `k8s/20-model-api.yaml` меняют `image: mi-mortality-api:1.0.1` на `image: mi-mortality-api:1.0.2`. Затем манифест применяют.

```bash
kubectl apply -f k8s/20-model-api.yaml
kubectl -n mi-mortality rollout status deployment/mi-mortality-api --timeout=120s
```

7. **Smoke-проверка после rollout.** Под перезапускается, поэтому старый port-forward умирает. Его запускают заново.

```bash
pkill -f 'port-forward svc/mi-mortality-api' || true
kubectl -n mi-mortality port-forward svc/mi-mortality-api 18000:8000 >/tmp/pf-api.log 2>&1 &

curl -s http://127.0.0.1:18000/health
curl -s http://127.0.0.1:18000/model/info
curl -s -X POST http://127.0.0.1:18000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": {"AGE": 60, "SEX": 1, "K_BLOOD": 5.0}}'
```

В `/model/info` поле `model_sha256` должно соответствовать новой production-модели. In-memory окно дрейфа и feedback очищаются при рестарте пода. JSONL на PVC сохраняются.

8. **Откат.**

- Плохой релиз образа. Если после `apply` появились ошибки или деградация, откатывают deployment.

```bash
kubectl -n mi-mortality rollout undo deployment/mi-mortality-api
kubectl -n mi-mortality rollout status deployment/mi-mortality-api
kubectl -n mi-mortality rollout history deployment/mi-mortality-api
```

- Плохая модель. Восстанавливают `models/backup/mi_mortality_model_pre_retrain.joblib` и `models/backup/mi_mortality_metadata_pre_retrain.json`. Потом пересобирают образ с новым тегом и раскатывают. Эталонная production-модель ДЗ 1 имеет SHA-256 `bc1dde0fd081f0aeecf2a7c6c861b9831fe55eccbf8f7bbf61f8d0456d2cb01e`.

- Алиас MLflow. Если создавалась новая зарегистрированная версия, алиас `champion` возвращают на предыдущую.

```python
from mlflow import MlflowClient
c = MlflowClient(tracking_uri="http://127.0.0.1:15000")
c.set_registered_model_alias("mi_mortality_voting", "champion", "1")
```
