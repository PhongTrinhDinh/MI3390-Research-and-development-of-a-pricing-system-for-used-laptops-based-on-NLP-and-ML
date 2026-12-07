from __future__ import annotations

import asyncio
import math
import os
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
import gradio as gr

from src.ml.predictor import LaptopPricePredictor
from src.utils.logger import get_logger
from serving.schemas import (
    TAXONOMY_VERSION,
    HealthResponse,
    MetadataResponse,
    PredictionRequest,
    PredictionResponse,
    TaxonomyResponse,
    get_ui_taxonomy,
)
from serving.ui import create_gradio_app

logger = get_logger("serving.app")


def _resolve_model_dir() -> Path:
    explicit = os.getenv("SERVING_MODEL_DIR")
    if explicit:
        return Path(explicit)
    return Path(os.getenv("MODEL_PRICING_DIR", "./models/pricing")) / "latest"


def _sync_model_from_s3_if_configured(model_dir: Path) -> None:
    """Sync latest CatBoost artifacts from S3 on startup when AWS_S3_BUCKET is set."""
    bucket = os.getenv("AWS_S3_BUCKET")
    if not bucket or os.getenv("SERVING_MODEL_DIR"):
        return
    aws_bin = shutil.which("aws")
    if not aws_bin:
        logger.warning("AWS_S3_BUCKET is set but 'aws' CLI was not found; using local model directory.")
        return
    s3_uri = f"s3://{bucket}/models/pricing/latest/"
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([aws_bin, "s3", "sync", s3_uri, str(model_dir)], check=True, timeout=60)
        logger.info("Synced model artifacts from %s to %s", s3_uri, model_dir)
    except Exception as exc:
        logger.warning("Failed to sync model from %s (%s); falling back to local cache.", s3_uri, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = _resolve_model_dir()
    _sync_model_from_s3_if_configured(model_dir)
    if (model_dir / "catboost_model.cbm").exists():
        try:
            app.state.predictor = LaptopPricePredictor(str(model_dir))
            logger.info("Loaded LaptopPricePredictor from %s", model_dir)
        except Exception as exc:
            app.state.predictor = None
            logger.error("Failed to load LaptopPricePredictor from %s: %s", model_dir, exc)
    else:
        app.state.predictor = None
        logger.warning("Model artifact not found at %s; serving in degraded mode.", model_dir)
    yield
    app.state.predictor = None


app = FastAPI(
    title="Laptop Price Prediction API",
    version="1.0.0",
    description="Serving layer for used-laptop price prediction using CatBoost and Gold-level features.",
    lifespan=lifespan,
)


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


@app.post("/api/v1/predictions", response_model=PredictionResponse, tags=["Predictions"])
async def predict_price(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Predict laptop price and fair price range from structured taxonomy specs."""
    predictor = _get_predictor(request)
    gold_features = payload.to_gold_features()
    result = await asyncio.to_thread(predictor.predict_one, gold_features)
    return PredictionResponse(
        predicted_price_vnd=_ceil_thousand(result["predicted_price_vnd"]),
        fair_price_min_vnd=_ceil_thousand(result["fair_price_min_vnd"]),
        fair_price_max_vnd=_ceil_thousand(result["fair_price_max_vnd"]),
    )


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


@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui")


gradio_demo = create_gradio_app(app)
app = gr.mount_gradio_app(app, gradio_demo, path="/ui")
