import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from fastapi.testclient import TestClient

from serving.app import app
from serving.schemas import PredictionRequest
from src.ml.artifacts import save_model_artifacts
from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS


@pytest.fixture()
def model_dir(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(20):
        row = {c: float(rng.integers(0, 2)) for c in BINARY_COLS}
        row.update({c: float(rng.uniform(4, 32)) for c in NUMERIC_COLS})
        row.update({c: rng.choice(["Apple", "Dell", "Lenovo"]) for c in CATEGORICAL_COLS})
        rows.append(row)
    X = pd.DataFrame(rows)[list(FEATURE_COLS)]
    y = np.log1p(10_000_000 + X["ram_gb_imputed"] * 500_000)

    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    meta = {
        "schema": {
            "feature_cols": list(FEATURE_COLS),
            "categorical_cols": list(CATEGORICAL_COLS),
            "numeric_cols": list(NUMERIC_COLS),
            "binary_cols": list(BINARY_COLS),
            "numeric_defaults": {c: 0.0 for c in NUMERIC_COLS},
        },
        "params": {"depth": 3},
        "best_iteration": 10,
        "test_metrics": {"rel_error_p80": 0.15, "r2_log": 0.85},
    }
    save_model_artifacts(model, str(tmp_path), meta, list(FEATURE_COLS))
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_health_ok(model_dir):
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model_loaded": True}


def test_metadata_returns_model_info(model_dir):
    with TestClient(app) as client:
        resp = client.get("/api/v1/metadata")
    assert resp.status_code == 200
    body = resp.json()
    assert body["best_iteration"] == 10
    assert body["test_metrics"]["rel_error_p80"] == 0.15
    assert "feature_cols" in body["schema_info"]
    assert "taxonomy_version" in body


def test_predict_one_valid_taxonomy_input(model_dir):
    payload = {
        "brand": "Apple",
        "series": "MacBook Pro",
        "cpu_tier": "Apple M3 Pro",
        "gpu_chip": "Apple Silicon GPU",
        "ram_gb": 16,
        "ssd_gb": 512,
        "resolution": "3K",
        "has_warranty": True,
    }
    with TestClient(app) as client:
        resp = client.post("/api/v1/predictions", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"predicted_price_vnd", "fair_price_min_vnd", "fair_price_max_vnd"}
    assert body["fair_price_min_vnd"] <= body["predicted_price_vnd"] <= body["fair_price_max_vnd"]
    for k in ("predicted_price_vnd", "fair_price_min_vnd", "fair_price_max_vnd"):
        assert isinstance(body[k], int)
        assert body[k] % 1000 == 0

    gold = PredictionRequest(**payload).to_gold_features()
    assert set(gold.keys()) == set(FEATURE_COLS)
    assert gold["cpu_vendor"] == "apple"
    assert gold["cpu_family"] == "apple-m"
    assert gold["cpu_gen_imputed"] == 3.0
    assert gold["gpu_type"] == "integrated"


def test_predict_rejects_invalid_taxonomy_or_mismatched_series(model_dir):
    with TestClient(app) as client:
        bad_brand = client.post(
            "/api/v1/predictions",
            json={
                "brand": "UnknownBrand",
                "series": "ThinkPad",
                "cpu_tier": "Core i5",
                "gpu_chip": "Intel Iris Xe Graphics",
                "ram_gb": 16,
                "ssd_gb": 512,
                "resolution": "FHD",
            },
        )
        assert bad_brand.status_code == 422

        mismatched = client.post(
            "/api/v1/predictions",
            json={
                "brand": "Apple",
                "series": "ThinkPad",
                "cpu_tier": "Apple M3",
                "gpu_chip": "Apple Silicon GPU",
                "ram_gb": 16,
                "ssd_gb": 512,
                "resolution": "FHD",
            },
        )
        assert mismatched.status_code == 422


def test_predict_allows_brand_without_series_like_masstel(model_dir):
    payload = {
        "brand": "Masstel",
        "cpu_tier": "Core i3",
        "gpu_chip": "Intel Graphics",
        "ram_gb": 8,
        "ssd_gb": 256,
        "resolution": "FHD",
    }
    with TestClient(app) as client:
        resp = client.post("/api/v1/predictions", json=payload)
    assert resp.status_code == 200

    gold = PredictionRequest(**payload).to_gold_features()
    assert gold["canonical_brand"] == "Masstel"
    assert gold["canonical_series"] == "unknown"
    assert gold["device_category"] == "unknown"
    assert gold["cpu_family"] == "core-i3"
    assert gold["gpu_family"] == "intel_uhd"


def test_predict_rejects_non_laptop_series_and_incompatible_hardware(model_dir):
    with TestClient(app) as client:
        monitor_req = client.post(
            "/api/v1/predictions",
            json={
                "brand": "Apple",
                "series": "Studio Display",
                "cpu_tier": "Apple M3",
                "gpu_chip": "Apple Silicon GPU",
                "ram_gb": 16,
                "ssd_gb": 512,
                "resolution": "5K",
            },
        )
        assert monitor_req.status_code == 422

        apple_cpu_on_dell = client.post(
            "/api/v1/predictions",
            json={
                "brand": "Dell",
                "series": "Inspiron",
                "cpu_tier": "Apple M3",
                "gpu_chip": "Intel Iris Xe Graphics",
                "ram_gb": 16,
                "ssd_gb": 512,
                "resolution": "FHD",
            },
        )
        assert apple_cpu_on_dell.status_code == 422

        rtx_on_apple = client.post(
            "/api/v1/predictions",
            json={
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Core i7",
                "gpu_chip": "NVIDIA GeForce RTX 4060",
                "ram_gb": 16,
                "ssd_gb": 512,
                "resolution": "3K",
            },
        )
        assert rtx_on_apple.status_code == 422


def test_degraded_mode_returns_503_when_model_missing_or_corrupt(tmp_path, monkeypatch):
    # Case 1: missing model directory
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 503
        assert h.json() == {"status": "degraded", "model_loaded": False}

        p = client.post(
            "/api/v1/predictions",
            json={
                "brand": "Dell",
                "series": "Inspiron",
                "cpu_tier": "Core i5",
                "gpu_chip": "Intel Iris Xe Graphics",
                "ram_gb": 16,
                "ssd_gb": 512,
                "resolution": "FHD",
            },
        )
        assert p.status_code == 503

    # Case 2: .cbm exists but metadata.json missing -> should not crash startup
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "catboost_model.cbm").write_bytes(b"corrupt")
    monkeypatch.setenv("SERVING_MODEL_DIR", str(corrupt_dir))
    with TestClient(app) as client:
        h2 = client.get("/health")
        assert h2.status_code == 503
        assert h2.json()["model_loaded"] is False


def test_s3_sync_runs_when_bucket_set_without_explicit_model_dir(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch
    from serving.app import _sync_model_from_s3_if_configured

    monkeypatch.delenv("SERVING_MODEL_DIR", raising=False)
    monkeypatch.setenv("AWS_S3_BUCKET", "my-test-bucket")
    monkeypatch.setenv("AWS_REGION", "ap-southeast-2")
    target = tmp_path / "models" / "latest"

    def _fake_download(bucket, key, dest_path):
        from pathlib import Path

        Path(dest_path).write_bytes(b"artifact-bytes")

    mock_client = MagicMock()
    mock_client.download_file.side_effect = _fake_download

    with patch("serving.app.boto3.client", return_value=mock_client) as mock_boto_client:
        _sync_model_from_s3_if_configured(target)

    mock_boto_client.assert_called_once()
    assert mock_boto_client.call_args.args == ("s3",)
    assert mock_boto_client.call_args.kwargs["region_name"] == "ap-southeast-2"
    assert mock_client.download_file.call_count == 2
    assert (target / "catboost_model.cbm").read_bytes() == b"artifact-bytes"
    assert (target / "metadata.json").read_bytes() == b"artifact-bytes"
    assert not (target / ".catboost_model.cbm.tmp").exists()
    assert not (target / ".metadata.json.tmp").exists()


def test_s3_sync_failure_preserves_existing_local_model(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch
    from botocore.exceptions import ClientError
    from serving.app import _sync_model_from_s3_if_configured

    monkeypatch.delenv("SERVING_MODEL_DIR", raising=False)
    monkeypatch.setenv("AWS_S3_BUCKET", "my-test-bucket")
    target = tmp_path / "models" / "latest"
    target.mkdir(parents=True)
    (target / "catboost_model.cbm").write_bytes(b"existing-cbm")
    (target / "metadata.json").write_bytes(b"existing-meta")

    def _fail_on_second(bucket, key, dest_path):
        from pathlib import Path

        if key.endswith("catboost_model.cbm"):
            Path(dest_path).write_bytes(b"new-cbm-partial")
            return
        raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "GetObject")

    mock_client = MagicMock()
    mock_client.download_file.side_effect = _fail_on_second

    with patch("serving.app.boto3.client", return_value=mock_client):
        _sync_model_from_s3_if_configured(target)

    assert (target / "catboost_model.cbm").read_bytes() == b"existing-cbm"
    assert (target / "metadata.json").read_bytes() == b"existing-meta"
    assert not (target / ".catboost_model.cbm.tmp").exists()
    assert not (target / ".metadata.json.tmp").exists()


def test_predict_rejects_cross_vendor_igpu_locked_gen_and_non_apple_18gb_ram(model_dir):
    base = {
        "brand": "Lenovo",
        "series": "ThinkPad",
        "cpu_tier": "Core i5",
        "cpu_gen": 12,
        "gpu_chip": "Intel Iris Xe Graphics",
        "ram_gb": 16,
        "ssd_gb": 512,
        "resolution": "FHD",
    }
    with TestClient(app) as client:
        assert client.post("/api/v1/predictions", json={**base, "gpu_chip": "AMD Radeon 780M"}).status_code == 422
        assert client.post("/api/v1/predictions", json={**base, "ram_gb": 18}).status_code == 422
        assert (
            client.post(
                "/api/v1/predictions",
                json={
                    **base,
                    "brand": "Apple",
                    "series": "MacBook Pro",
                    "cpu_tier": "Apple M3",
                    "cpu_gen": 14,
                    "gpu_chip": "Apple Silicon GPU",
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/predictions",
                json={
                    **base,
                    "brand": "Apple",
                    "series": "MacBook Air",
                    "cpu_tier": "Apple M3",
                    "cpu_gen": 3,
                    "gpu_chip": "Apple Silicon GPU",
                    "touch_sensitive": "touch",
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/predictions",
                json={**base, "resolution": "5K"},
            ).status_code
            == 422
        )


def test_predict_emits_ascii_x_input_warnings_header_while_preserving_response_body(model_dir):
    payload = {
        "brand": "Lenovo",
        "series": "ThinkPad",
        "cpu_tier": "Core i5",
        "cpu_gen": 12,
        "gpu_chip": "Intel Iris Xe Graphics",
        "ram_gb": 16,
        "ssd_gb": 512,
        "resolution": "FHD",
        "is_like_new": True,
        "is_repaired": True,
    }
    with TestClient(app) as client:
        resp = client.post("/api/v1/predictions", json=payload)
        diag = client.post("/api/v1/predictions/validate", json=payload)
    assert resp.status_code == 200
    assert set(resp.json().keys()) == {"predicted_price_vnd", "fair_price_min_vnd", "fair_price_max_vnd"}
    warn_hdr = resp.headers.get("x-input-warnings", "")
    assert "S1_LIKE_NEW_AND_REPAIRED" in warn_hdr
    warn_hdr.encode("ascii")

    assert diag.status_code == 200
    diag_body = diag.json()
    assert diag_body["valid"] is True
    assert any(w["code"] == "S1_LIKE_NEW_AND_REPAIRED" for w in diag_body["soft_warnings"])


def test_validate_endpoint_returns_structured_errors_even_in_degraded_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    bad_payload = {
        "brand": "Apple",
        "series": "MacBook Air",
        "cpu_tier": "Apple M3",
        "cpu_gen": 3,
        "gpu_chip": "Apple Silicon GPU",
        "ram_gb": 16,
        "ssd_gb": 512,
        "resolution": "FHD",
        "touch_sensitive": "touch",
    }
    with TestClient(app) as client:
        diag = client.post("/api/v1/predictions/validate", json=bad_payload)
    assert diag.status_code == 200
    body = diag.json()
    assert body["valid"] is False
    assert any(e["code"] == "H5_APPLE_TOUCHSCREEN_UNSUPPORTED" for e in body["hard_errors"])


def test_intel_mac_default_gen_is_10():
    req = PredictionRequest(
        brand="Apple",
        series="MacBook Pro",
        cpu_tier="Core i7",
        gpu_chip="Intel Graphics",
        ram_gb=16,
        ssd_gb=512,
        resolution="3K",
    )
    assert req.to_gold_features()["cpu_gen_imputed"] == 10.0


def test_taxonomy_excludes_5k_resolution(model_dir):
    with TestClient(app) as client:
        resp = client.get("/api/v1/taxonomy")
    assert resp.status_code == 200
    res_names = [r["name"] for r in resp.json()["resolutions"]]
    assert "5K" not in res_names
