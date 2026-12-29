from __future__ import annotations

import asyncio
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from serving.schemas import (
    TAXONOMY_VERSION,
    HealthResponse,
    MetadataResponse,
    PredictionRequest,
    PredictionResponse,
    TaxonomyResponse,
    get_ui_taxonomy,
)
from src.ml.predictor import LaptopPricePredictor
from src.utils.logger import get_logger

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
