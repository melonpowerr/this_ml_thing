"""FastAPI model service with Prometheus metrics, prediction logs and online drift monitoring."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .model_service import ROOT, ModelService

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
logger = logging.getLogger("mi_mortality_api")

app = FastAPI(
    title="MI Mortality Prediction API",
    version="1.0.0",
    description="Serving and monitoring API for the hw1 myocardial infarction lethal outcome model.",
)

service = ModelService()

PREDICTION_LOG_PATH = os.getenv("PREDICTION_LOG_PATH", str(ROOT / "data/logs/predictions.jsonl"))
FEEDBACK_LOG_PATH = os.getenv("FEEDBACK_LOG_PATH", str(ROOT / "data/logs/feedback.jsonl"))
_log_lock = threading.Lock()

REQUESTS_TOTAL = Counter(
    "mi_requests_total",
    "Total HTTP requests to the model service",
    ["method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "mi_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
REQUESTS_IN_PROGRESS = Gauge(
    "mi_requests_in_progress",
    "Number of in-flight HTTP requests",
)
PREDICTIONS_TOTAL = Counter(
    "mi_predictions_total",
    "Model predictions by class",
    ["prediction"],
)
PREDICTION_PROBABILITY = Histogram(
    "mi_prediction_probability",
    "Distribution of predicted probability of lethal outcome",
    buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
PREDICTION_ERRORS_TOTAL = Counter(
    "mi_prediction_errors_total",
    "Model prediction errors",
)
FEEDBACK_TOTAL = Counter(
    "mi_feedback_total",
    "Received ground-truth feedback by label",
    ["true_label"],
)
FEEDBACK_MATCHED_TOTAL = Counter(
    "mi_feedback_matched_total",
    "Feedback records matched to a stored prediction",
)
FEEDBACK_F1 = Gauge("mi_feedback_f1", "Rolling F1 on matched feedback labels")
FEEDBACK_ACCURACY = Gauge("mi_feedback_accuracy", "Rolling accuracy on matched feedback labels")
FEEDBACK_LABELED_TOTAL = Gauge("mi_feedback_labeled_total", "Matched feedback labels in the rolling quality window")
FEEDBACK_F1_BASELINE = Gauge("mi_feedback_f1_baseline", "Baseline held-out test F1 for comparison")
_feedback_window: deque[tuple[int, int]] = deque(maxlen=int(os.getenv("FEEDBACK_WINDOW_SIZE", "200")))
_feedback_lock = threading.Lock()
_baseline_f1 = float(service.metadata.get("metrics_test_threshold_0.5", {}).get("F1", 0.5957446808510638))
FEEDBACK_F1_BASELINE.set(_baseline_f1)
FEEDBACK_F1.set(0.0)
FEEDBACK_ACCURACY.set(0.0)
FEEDBACK_LABELED_TOTAL.set(0.0)
DRIFT_MAX_PSI = Gauge("mi_drift_max_psi", "Maximum PSI across monitored features")
DRIFT_DRIFTED_FEATURES = Gauge("mi_drifted_features_count", "Number of features with major drift (PSI >= 0.25)")
DRIFT_MODERATE_FEATURES = Gauge("mi_drift_moderate_features_count", "Number of features with moderate drift (0.1 <= PSI < 0.25)")
DRIFT_DRIFTED_SHARE = Gauge("mi_drifted_features_share", "Share of features with major drift")
DRIFT_DETECTED = Gauge("mi_drift_detected", "1 if data drift is detected in the current window, else 0")
DRIFT_WINDOW_ROWS = Gauge("mi_drift_window_rows", "Number of prediction rows in the drift window")
DRIFT_LAST_UPDATE = Gauge("mi_drift_last_update_timestamp_seconds", "Unix timestamp of last drift update")
MODEL_LOADED = Gauge("mi_model_loaded", "1 if the model is loaded")
MODEL_LOADED.set(1)


def _write_jsonl(path: str, record: dict[str, Any]) -> None:
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _log_lock:
            with p.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:  # pragma: no cover
        logger.warning(json.dumps({"event": "log_write_error", "path": path, "error": str(exc)}))


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict, description="Raw model input features; missing values are imputed from train reference.")
    request_id: str | None = Field(default=None, description="Optional client request id; generated if omitted.")


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest]


class FeedbackRequest(BaseModel):
    request_id: str
    true_label: int = Field(..., ge=0, le=1, description="Ground-truth label: 1 = lethal outcome, 0 = survived.")
    comment: str | None = None


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.perf_counter()
    REQUESTS_IN_PROGRESS.inc()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        status_code = 500
        logger.exception(json.dumps({"event": "unhandled_exception", "path": request.url.path}))
        raise
    finally:
        elapsed = time.perf_counter() - start
        REQUESTS_IN_PROGRESS.dec()
        route = request.scope.get("route")
        endpoint = getattr(route, "path", request.url.path)
        REQUESTS_TOTAL.labels(request.method, endpoint, str(status_code)).inc()
        REQUEST_DURATION.labels(request.method, endpoint).observe(elapsed)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": service.model_name,
        "model_version": service.model_version,
        "threshold": service.threshold,
        "drift_window_rows": len(service.drift_window),
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    return {
        "model_name": service.model_name,
        "model_version": service.model_version,
        "model_sha256": service.model_sha256,
        "decision_threshold": service.threshold,
        "task": service.metadata.get("task", "binary classification"),
        "target": service.metadata.get("target", "death = (LET_IS > 0)"),
        "features_expected": len(service.features),
        "raw_features_expected": len(service.raw_input_features),
        "derived_features": service.reference_stats.get("derived_features", []),
        "test_metrics_threshold_0.5": service.metadata.get("metrics_test_threshold_0.5"),
        "drift_thresholds": {
            "psi_major": 0.25,
            "psi_moderate": 0.10,
            "drifted_share": 0.20,
        },
    }


def _handle_predict(req: PredictRequest) -> dict[str, Any]:
    request_id = req.request_id or str(uuid.uuid4())
    started = time.perf_counter()
    try:
        result = service.predict(req.features)
    except ValueError as exc:
        PREDICTION_ERRORS_TOTAL.inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        PREDICTION_ERRORS_TOTAL.inc()
        logger.exception(json.dumps({"event": "prediction_error", "request_id": request_id, "error": str(exc)}))
        raise HTTPException(status_code=500, detail="Model prediction failed") from exc
    latency_ms = (time.perf_counter() - started) * 1000.0
    service.record_prediction(request_id, result["prediction"])

    PREDICTIONS_TOTAL.labels(str(result["prediction"])).inc()
    PREDICTION_PROBABILITY.observe(result["probability"])
    drift_summary = service.update_drift(result["prepared_features"])
    DRIFT_MAX_PSI.set(drift_summary.get("max_psi", 0.0))
    DRIFT_DRIFTED_FEATURES.set(drift_summary.get("drifted_features_count", 0))
    DRIFT_MODERATE_FEATURES.set(drift_summary.get("moderate_features_count", 0))
    DRIFT_DRIFTED_SHARE.set(drift_summary.get("drifted_features_share", 0.0))
    DRIFT_DETECTED.set(1 if drift_summary.get("drift_detected") else 0)
    DRIFT_WINDOW_ROWS.set(drift_summary.get("n_rows", 0))
    DRIFT_LAST_UPDATE.set(time.time())

    timestamp = datetime.now(timezone.utc).isoformat()
    log_record = {
        "event": "prediction",
        "timestamp": timestamp,
        "request_id": request_id,
        "prediction": result["prediction"],
        "probability": result["probability"],
        "threshold": result["threshold"],
        "model_name": result["model_name"],
        "model_version": result["model_version"],
        "latency_ms": latency_ms,
        "features": result["prepared_features"],
    }
    logger.info(json.dumps(log_record, ensure_ascii=False))
    _write_jsonl(PREDICTION_LOG_PATH, log_record)

    response = {
        "request_id": request_id,
        "timestamp": timestamp,
        "prediction": result["prediction"],
        "probability": result["probability"],
        "threshold": result["threshold"],
        "model_name": result["model_name"],
        "model_version": result["model_version"],
        "latency_ms": latency_ms,
    }
    return response


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    return _handle_predict(req)


@app.post("/predict/batch")
def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
    if len(req.items) > 200:
        raise HTTPException(status_code=422, detail="Batch size limit is 200")
    return {"predictions": [_handle_predict(item) for item in req.items]}


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict[str, Any]:
    predicted = service.get_prediction(req.request_id)
    rolling_f1: float | None = None
    if predicted is not None:
        with _feedback_lock:
            _feedback_window.append((int(predicted), int(req.true_label)))
            tp = sum(1 for p, t in _feedback_window if p == 1 and t == 1)
            fp = sum(1 for p, t in _feedback_window if p == 1 and t == 0)
            fn = sum(1 for p, t in _feedback_window if p == 0 and t == 1)
            tn = sum(1 for p, t in _feedback_window if p == 0 and t == 0)
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom else 0.0
            accuracy = (tp + tn) / len(_feedback_window)
            FEEDBACK_F1.set(f1)
            FEEDBACK_ACCURACY.set(accuracy)
            FEEDBACK_LABELED_TOTAL.set(len(_feedback_window))
            rolling_f1 = round(float(f1), 6)
        FEEDBACK_MATCHED_TOTAL.inc()
    record = {
        "event": "feedback",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": req.request_id,
        "true_label": req.true_label,
        "prediction": predicted,
        "comment": req.comment,
    }
    FEEDBACK_TOTAL.labels(str(req.true_label)).inc()
    logger.info(json.dumps(record, ensure_ascii=False))
    _write_jsonl(FEEDBACK_LOG_PATH, record)
    return {
        "status": "recorded",
        "request_id": req.request_id,
        "true_label": req.true_label,
        "matched_prediction": predicted,
        "rolling_f1": rolling_f1,
        "labeled_feedback_window": len(_feedback_window),
    }


@app.get("/drift/summary")
def drift_summary() -> dict[str, Any]:
    summary = dict(service.last_drift)
    feature_results = summary.get("features", {})
    if feature_results:
        top = sorted(feature_results.items(), key=lambda kv: kv[1].get("psi", 0.0), reverse=True)[:15]
        summary["top_features"] = [
            {"feature": name, **values} for name, values in top
        ]
        summary["features"] = {k: v for k, v in top}
    return summary


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})
