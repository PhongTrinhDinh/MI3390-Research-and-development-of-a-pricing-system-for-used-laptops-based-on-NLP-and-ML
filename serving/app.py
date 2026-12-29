from __future__ import annotations

import asyncio
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from serving.metrics import MonitoringState, status_class_for
from serving.schemas import (
    TAXONOMY_VERSION,
    ContradictionIssueItem,
    HealthResponse,
    MetadataResponse,
    MonitoringSummaryResponse,
    PredictionFeedbackRequest,
    PredictionFeedbackResponse,
    PredictionRequest,
    PredictionResponse,
    TaxonomyResponse,
    ValidationDiagnosticsResponse,
    get_ui_taxonomy,
)
from src.ml.artifacts import load_reference_profile
from src.ml.predictor import LaptopPricePredictor
from src.monitoring.config import MonitoringConfig
from src.monitoring.structured_logger import bind_log_context
from src.utils.logger import get_logger
from src.validation.input_consistency import evaluate_online_input

logger = get_logger("serving.app")

_DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def _resolve_model_dir() -> Path:
    explicit = os.getenv("SERVING_MODEL_DIR")
    if explicit:
        return Path(explicit)
    return Path(os.getenv("MODEL_PRICING_DIR", "./models/pricing")) / "latest"


def _resolve_frontend_dist() -> Path:
    explicit = os.getenv("SERVING_FRONTEND_DIST_DIR")
    return (Path(explicit) if explicit else _DEFAULT_FRONTEND_DIST).resolve()


_MODEL_ARTIFACT_FILES: tuple[str, ...] = ("catboost_model.cbm", "metadata.json")
_OPTIONAL_ARTIFACT_FILES: tuple[str, ...] = ("reference_profile.json",)
_S3_MODEL_PREFIX = "models/pricing/latest"


def _sync_model_from_s3_if_configured(model_dir: Path) -> None:
    """Download latest CatBoost artifacts from S3 on startup when AWS_S3_BUCKET is set."""
    bucket = os.getenv("AWS_S3_BUCKET")
    if not bucket or os.getenv("SERVING_MODEL_DIR"):
        return

    s3_config = Config(
        retries={"total_max_attempts": 2, "mode": "standard"},
        connect_timeout=5,
        read_timeout=30,
    )
    s3_client = boto3.client(
        "s3",
        region_name=os.getenv("AWS_REGION") or None,
        config=s3_config,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    staged_files: list[tuple[Path, Path]] = []
    try:
        for filename in _MODEL_ARTIFACT_FILES:
            key = f"{_S3_MODEL_PREFIX}/{filename}"
            tmp_path = model_dir / f".{filename}.tmp"
            final_path = model_dir / filename
            s3_client.download_file(bucket, key, str(tmp_path))
            staged_files.append((tmp_path, final_path))
        for tmp_path, final_path in staged_files:
            tmp_path.replace(final_path)
        logger.info("Synced model artifacts from s3://%s/%s/ to %s", bucket, _S3_MODEL_PREFIX, model_dir)
    except (BotoCoreError, ClientError, OSError) as exc:
        for filename in _MODEL_ARTIFACT_FILES:
            (model_dir / f".{filename}.tmp").unlink(missing_ok=True)
        logger.warning(
            "Failed to sync model from s3://%s/%s/ (%s); falling back to local cache.",
            bucket,
            _S3_MODEL_PREFIX,
            exc,
        )


def _sync_optional_reference_from_s3_if_configured(model_dir: Path) -> None:
    """Best-effort download of reference_profile.json without blocking startup if missing."""
    bucket = os.getenv("AWS_S3_BUCKET")
    if not bucket or os.getenv("SERVING_MODEL_DIR"):
        return

    s3_config = Config(
        retries={"total_max_attempts": 1, "mode": "standard"},
        connect_timeout=3,
        read_timeout=15,
    )
    s3_client = boto3.client(
        "s3",
        region_name=os.getenv("AWS_REGION") or None,
        config=s3_config,
    )
    for filename in _OPTIONAL_ARTIFACT_FILES:
        tmp_path = model_dir / f".{filename}.tmp"
        final_path = model_dir / filename
        try:
            s3_client.download_file(bucket, f"{_S3_MODEL_PREFIX}/{filename}", str(tmp_path))
            tmp_path.replace(final_path)
            logger.info("Synced optional monitoring artifact %s from s3://%s", filename, bucket)
        except (BotoCoreError, ClientError, OSError):
            tmp_path.unlink(missing_ok=True)


async def _background_monitoring_loop(state: MonitoringState) -> None:
    interval = max(float(state.config.drift_eval_interval_seconds), 5.0)
    try:
        while True:
            await asyncio.sleep(interval)
            state.collect_system_metrics()
            state.refresh_online_drift()
    except asyncio.CancelledError:
        return


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = _resolve_model_dir()
    _sync_model_from_s3_if_configured(model_dir)
    _sync_optional_reference_from_s3_if_configured(model_dir)

    baseline_metrics: dict[str, float] = {}
    if (model_dir / "catboost_model.cbm").exists():
        try:
            app.state.predictor = LaptopPricePredictor(str(model_dir))
            baseline_metrics = dict((app.state.predictor.metadata.get("test_metrics") or {}))
            logger.info("Loaded LaptopPricePredictor from %s", model_dir)
        except Exception as exc:
            app.state.predictor = None
            logger.error("Failed to load LaptopPricePredictor from %s: %s", model_dir, exc)
    else:
        app.state.predictor = None
        logger.warning("Model artifact not found at %s; serving in degraded mode.", model_dir)

    reference_profile = load_reference_profile(model_dir)
    if not baseline_metrics and reference_profile:
        baseline_metrics = dict(reference_profile.get("baseline_metrics") or {})

    monitoring = MonitoringState(
        taxonomy_version=TAXONOMY_VERSION,
        config=MonitoringConfig.from_env(),
        reference_profile=reference_profile,
        baseline_metrics=baseline_metrics,
    )
    monitoring.set_model_loaded(app.state.predictor is not None)
    app.state.monitoring = monitoring

    monitor_task = asyncio.create_task(_background_monitoring_loop(monitoring))
    try:
        yield
    finally:
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass
        app.state.predictor = None
        app.state.monitoring = None


app = FastAPI(
    title="Laptop Price Prediction API",
    version="1.0.0",
    description="Serving layer for used-laptop price prediction using CatBoost and Gold-level features.",
    lifespan=lifespan,
)


def _get_monitoring(request: Request) -> MonitoringState | None:
    return getattr(request.app.state, "monitoring", None)


def _resolve_route_label(request: Request) -> str:
    route_obj = request.scope.get("route")
    path = getattr(route_obj, "path", None)
    if path and path != "/{asset_path:path}":
        return str(path)
    return "unmatched"


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = request_id
    monitoring = _get_monitoring(request)
    start = time.perf_counter()
    method = request.method
    initial_route = "unmatched"
    status_code = 500

    with bind_log_context(request_id=request_id, entry_point="online_api"):
        if monitoring is not None:
            initial_route = _resolve_route_label(request)
            monitoring.metrics.http_requests_in_progress.labels(method=method, route=initial_route).inc()
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - start
            route_label = _resolve_route_label(request)
            if monitoring is not None:
                monitoring.metrics.http_requests_in_progress.labels(method=method, route=initial_route).dec()
                monitoring.record_http_request(method, route_label, status_code, elapsed)
                monitoring.access_logger.log_event(
                    event="http_request",
                    request_id=request_id,
                    entry_point="online_api",
                    method=method,
                    route=route_label,
                    status_code=status_code,
                    status_class=status_class_for(status_code),
                    latency_ms=round(elapsed * 1000.0, 3),
                )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    monitoring = _get_monitoring(request)
    if monitoring is not None:
        errors = exc.errors()
        if not errors:
            monitoring.record_validation_error("body")
        else:
            for err in errors:
                loc = err.get("loc") or ("body",)
                label = ".".join(str(part) for part in loc if part != "body") or "body"
                monitoring.record_validation_error(label)
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


def _get_predictor(request: Request) -> LaptopPricePredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Pricing model is not loaded.")
    return predictor


def _ceil_thousand(val: float) -> int:
    return int(math.ceil(val / 1000.0)) * 1000


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    tags=["System"],
)
async def health(request: Request, response: Response) -> HealthResponse:
    """Check service and model readiness."""
    loaded = getattr(request.app.state, "predictor", None) is not None
    if not loaded:
        response.status_code = 503
    return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded)


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics(request: Request) -> Response:
    """Expose Prometheus metrics for scraping."""
    monitoring = _get_monitoring(request)
    if monitoring is None:
        return Response(content=b"", media_type=CONTENT_TYPE_LATEST)
    monitoring.collect_system_metrics()
    return Response(content=monitoring.metrics.render_prometheus(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/v1/monitoring/summary", response_model=MonitoringSummaryResponse, tags=["Monitoring"])
async def monitoring_summary(request: Request) -> MonitoringSummaryResponse:
    """Return a concise JSON snapshot of operational, drift, and accuracy telemetry."""
    monitoring = _get_monitoring(request)
    if monitoring is None:
        return MonitoringSummaryResponse(status="degraded", operational={"model_loaded": False})
    monitoring.collect_system_metrics()
    return MonitoringSummaryResponse(**monitoring.build_summary())


@app.post("/api/v1/predictions/validate", response_model=ValidationDiagnosticsResponse, tags=["Predictions"])
async def validate_prediction_input(payload: dict) -> ValidationDiagnosticsResponse:
    """Return structured hard contradiction errors and soft warnings without raising HTTP 422."""
    issues = evaluate_online_input(payload)
    hard_errors = [
        ContradictionIssueItem(code=i.code, tier=i.tier, field=i.field, message=i.message)
        for i in issues
        if i.tier == "hard"
    ]
    soft_warnings = [
        ContradictionIssueItem(code=i.code, tier=i.tier, field=i.field, message=i.message)
        for i in issues
        if i.tier == "soft"
    ]
    return ValidationDiagnosticsResponse(
        valid=len(hard_errors) == 0,
        hard_errors=hard_errors,
        soft_warnings=soft_warnings,
    )


@app.post("/api/v1/predictions", response_model=PredictionResponse, tags=["Predictions"])
async def predict_price(
    payload: PredictionRequest,
    request: Request,
    response: Response,
) -> PredictionResponse:
    """Predict laptop price and fair price range from structured taxonomy specs."""
    predictor = _get_predictor(request)
    soft_warnings = payload.get_soft_warnings()
    if soft_warnings:
        warning_codes = ",".join(w.code for w in soft_warnings)
        response.headers["X-Input-Warnings"] = warning_codes
        logger.warning(
            "Prediction input soft contradictions detected (request_id=%s): %s",
            getattr(request.state, "request_id", None),
            warning_codes,
        )
    gold_features = payload.to_gold_features()
    t0 = time.perf_counter()
    try:
        result = await asyncio.to_thread(predictor.predict_one, gold_features)
    except Exception:
        monitoring = _get_monitoring(request)
        if monitoring is not None:
            monitoring.record_prediction_error(time.perf_counter() - t0)
        raise
    inference_seconds = time.perf_counter() - t0

    output = {
        "predicted_price_vnd": _ceil_thousand(result["predicted_price_vnd"]),
        "fair_price_min_vnd": _ceil_thousand(result["fair_price_min_vnd"]),
        "fair_price_max_vnd": _ceil_thousand(result["fair_price_max_vnd"]),
    }
    prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
    response.headers["X-Prediction-ID"] = prediction_id

    monitoring = _get_monitoring(request)
    if monitoring is not None:
        monitoring.record_prediction(
            prediction_id=prediction_id,
            request_id=getattr(request.state, "request_id", None),
            raw_input=payload.model_dump(mode="json"),
            gold_features=gold_features,
            prediction_output=output,
            inference_seconds=inference_seconds,
        )

    return PredictionResponse(**output)


@app.post("/api/v1/feedback", response_model=PredictionFeedbackResponse, tags=["Monitoring"])
async def submit_feedback(payload: PredictionFeedbackRequest, request: Request) -> PredictionFeedbackResponse:
    """Record delayed ground-truth price for a prior prediction and update rolling accuracy."""
    monitoring = _get_monitoring(request)
    if monitoring is None:
        raise HTTPException(status_code=503, detail="Monitoring state is not initialized.")
    result = monitoring.record_feedback(
        prediction_id=payload.prediction_id,
        actual_price_vnd=payload.actual_price_vnd,
        notes=payload.notes,
        request_id=getattr(request.state, "request_id", None),
    )
    if result is None:
        raise HTTPException(status_code=404, detail=f"Prediction ID '{payload.prediction_id}' not found.")
    return PredictionFeedbackResponse(**result)


@app.get("/api/v1/metadata", response_model=MetadataResponse, tags=["Metadata"])
async def get_metadata(request: Request) -> MetadataResponse:
    """Return metadata of the active pricing model and taxonomy version."""
    predictor = _get_predictor(request)
    meta = predictor.metadata
    return MetadataResponse(
        taxonomy_version=TAXONOMY_VERSION,
        schema_info=meta.get("schema", {}),
        params=meta.get("params", {}),
        best_iteration=meta.get("best_iteration"),
        test_metrics=meta.get("test_metrics", {}),
    )


@app.get("/api/v1/taxonomy", response_model=TaxonomyResponse, tags=["Metadata"])
async def get_taxonomy() -> TaxonomyResponse:
    """Return structured hardware taxonomy options for dynamic UI cascading."""
    return get_ui_taxonomy()


_SPA_INDEX_HEADERS: dict[str, str] = {"Cache-Control": "no-cache"}


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False, response_model=None)
async def serve_spa_root() -> Response:
    """Serve the compiled Vue SPA entrypoint at /."""
    try:
        index_file = _resolve_frontend_dist() / "index.html"
        is_ready = index_file.is_file()
    except (OSError, ValueError):
        is_ready = False
    if is_ready:
        return FileResponse(index_file, headers=_SPA_INDEX_HEADERS)
    return JSONResponse(
        status_code=404,
        content={"detail": "Frontend SPA build not found. Run 'npm run build' in frontend/."},
    )


@app.api_route("/{asset_path:path}", methods=["GET", "HEAD"], include_in_schema=False, response_model=None)
async def serve_spa_assets(asset_path: str) -> Response:
    """Serve built static assets from frontend/dist and SPA client routes without shadowing /api."""
    if asset_path == "api" or asset_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not Found")

    try:
        dist_dir = _resolve_frontend_dist()
        if not dist_dir.is_dir():
            raise HTTPException(status_code=404, detail="Not Found")

        candidate = (dist_dir / asset_path).resolve()
        if not candidate.is_relative_to(dist_dir):
            raise HTTPException(status_code=404, detail="Not Found")

        if candidate.is_file():
            headers = _SPA_INDEX_HEADERS if candidate.name == "index.html" else None
            return FileResponse(candidate, headers=headers)

        index_file = dist_dir / "index.html"
        if index_file.is_file() and "." not in Path(asset_path).name:
            return FileResponse(index_file, headers=_SPA_INDEX_HEADERS)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Not Found") from exc

    raise HTTPException(status_code=404, detail="Not Found")
