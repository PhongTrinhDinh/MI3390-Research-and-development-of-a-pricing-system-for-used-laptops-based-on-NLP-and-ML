from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from fastapi.testclient import TestClient

from serving.app import app
from src.ml.artifacts import save_model_artifacts
from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS

QUICK_PRESET_PAYLOADS = [
    {
        "brand": "Apple",
        "series": "MacBook Pro",
        "cpu_tier": "Apple M3 Pro",
        "cpu_gen": 3,
        "gpu_chip": "Apple Silicon GPU",
        "ram_gb": 18,
        "ssd_gb": 512,
        "screen_size_inch": 14.2,
        "resolution": "3K",
        "has_warranty": True,
        "is_like_new": True,
        "has_bundle": True,
        "is_repaired": False,
        "touch_sensitive": "no_touch",
        "origin_type": "chinh_hang",
        "region_group": "hcm",
        "hdd_gb": 0,
        "seller_sold_count": 0,
    },
    {
        "brand": "ASUS",
        "series": "TUF Gaming",
        "cpu_tier": "Core i7",
        "cpu_gen": 13,
        "gpu_chip": "NVIDIA GeForce RTX 4060",
        "ram_gb": 16,
        "ssd_gb": 512,
        "screen_size_inch": 15.6,
        "resolution": "FHD",
        "has_warranty": True,
        "is_like_new": False,
        "has_bundle": True,
        "is_repaired": False,
        "touch_sensitive": "no_touch",
        "origin_type": "chinh_hang",
        "region_group": "hanoi",
        "hdd_gb": 0,
        "seller_sold_count": 0,
    },
    {
        "brand": "Lenovo",
        "series": "ThinkPad",
        "cpu_tier": "Core i5",
        "cpu_gen": 12,
        "gpu_chip": "Intel Iris Xe Graphics",
        "ram_gb": 16,
        "ssd_gb": 512,
        "screen_size_inch": 14.0,
        "resolution": "FHD",
        "has_warranty": False,
        "is_like_new": True,
        "has_bundle": False,
        "is_repaired": False,
        "touch_sensitive": "no_touch",
        "origin_type": "xach_tay",
        "region_group": "hcm",
        "hdd_gb": 0,
        "seller_sold_count": 0,
    },
    {
        "brand": "Acer",
        "series": "Aspire",
        "cpu_tier": "Core i3",
        "cpu_gen": 11,
        "gpu_chip": "Intel Graphics",
        "ram_gb": 8,
        "ssd_gb": 256,
        "screen_size_inch": 15.6,
        "resolution": "FHD",
        "has_warranty": False,
        "is_like_new": False,
        "has_bundle": False,
        "is_repaired": False,
        "touch_sensitive": "no_touch",
        "origin_type": "chinh_hang",
        "region_group": "tier_2",
        "hdd_gb": 0,
        "seller_sold_count": 0,
    },
]


@pytest.fixture()
def ready_model_dir(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(24):
        row = {c: float(rng.integers(0, 2)) for c in BINARY_COLS}
        row.update({c: float(rng.uniform(8, 32)) for c in NUMERIC_COLS})
        row.update({c: rng.choice(["Apple", "ASUS", "Lenovo", "Acer"]) for c in CATEGORICAL_COLS})
        rows.append(row)
    X = pd.DataFrame(rows)[list(FEATURE_COLS)]
    y = np.log1p(12_000_000 + X["ram_gb_imputed"] * 450_000)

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
        "test_metrics": {"r2_log": 0.864, "rel_error_p80": 0.15},
    }
    save_model_artifacts(model, str(tmp_path), meta, list(FEATURE_COLS))
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture()
def fake_spa_dist(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><html lang='vi'><body><div id='app'>Vue SPA</div></body></html>",
        encoding="utf-8",
    )
    (assets / "app.js").write_text("console.log('laptop-spa');", encoding="utf-8")
    monkeypatch.setenv("SERVING_FRONTEND_DIST_DIR", str(dist))
    return dist


def test_taxonomy_works_in_degraded_mode_and_excludes_non_laptops(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(app) as client:
        tax_resp = client.get("/api/v1/taxonomy")
        assert tax_resp.status_code == 200
        data = tax_resp.json()
        assert "Apple" in data["brands"]
        assert "Masstel" in data["brands"]
        assert "MacBook Pro" in data["series_by_brand"]["Apple"]
        assert "Studio Display" not in data["series_by_brand"]["Apple"]
        assert data["series_by_brand"]["Masstel"] == []


def test_spa_root_and_assets_served_without_shadowing_api(fake_spa_dist, tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "Vue SPA" in root.text
        assert root.headers.get("cache-control") == "no-cache"

        head_root = client.head("/")
        assert head_root.status_code == 200
        assert head_root.headers.get("cache-control") == "no-cache"

        js = client.get("/assets/app.js")
        assert js.status_code == 200
        assert "laptop-spa" in js.text
        assert js.headers.get("cache-control") != "no-cache"

        head_js = client.head("/assets/app.js")
        assert head_js.status_code == 200

        spa_route = client.get("/valuation")
        assert spa_route.status_code == 200
        assert "Vue SPA" in spa_route.text
        assert spa_route.headers.get("cache-control") == "no-cache"

        direct_index = client.get("/index.html")
        assert direct_index.status_code == 200
        assert direct_index.headers.get("cache-control") == "no-cache"

        missing_asset = client.get("/assets/missing.js")
        assert missing_asset.status_code == 404

        unknown_api = client.get("/api/v1/does-not-exist")
        assert unknown_api.status_code == 404
        assert unknown_api.json() == {"detail": "Not Found"}

        health = client.get("/health")
        assert health.status_code == 503
        assert health.json() == {"status": "degraded", "model_loaded": False}


def test_spa_malformed_paths_return_404_instead_of_500(fake_spa_dist, tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(app, raise_server_exceptions=False) as client:
        null_byte = client.get("/%00")
        assert null_byte.status_code == 404
        assert null_byte.json() == {"detail": "Not Found"}

        overlong = client.get("/" + ("a" * 300) + ".js")
        assert overlong.status_code == 404
        assert overlong.json() == {"detail": "Not Found"}


def test_missing_frontend_dist_returns_clean_404_json(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_FRONTEND_DIST_DIR", str(tmp_path / "unbuilt-dist"))
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 404
        assert "npm run build" in root.json()["detail"]


def test_all_four_quick_presets_pass_strict_prediction_contract(ready_model_dir):
    with TestClient(app) as client:
        for preset_payload in QUICK_PRESET_PAYLOADS:
            resp = client.post("/api/v1/predictions", json=preset_payload)
            assert resp.status_code == 200, f"Preset failed: {preset_payload['brand']}"
            body = resp.json()
            assert 0 < body["fair_price_min_vnd"] <= body["predicted_price_vnd"] <= body["fair_price_max_vnd"]
            assert body["predicted_price_vnd"] % 1000 == 0

        # Ensure extra frontend keys like asking_price_million are rejected by backend
        bad_payload = {**QUICK_PRESET_PAYLOADS[0], "asking_price_million": 36.5}
        rejected = client.post("/api/v1/predictions", json=bad_payload)
        assert rejected.status_code == 422


def test_frontend_fallback_taxonomy_seed_matches_backend_taxonomy():
    import json
    import re
    from pathlib import Path

    from serving.schemas import TaxonomyResponse, get_ui_taxonomy

    presets_path = Path(__file__).resolve().parent.parent / "frontend" / "src" / "constants" / "presets.ts"
    source = presets_path.read_text(encoding="utf-8")
    marker = "export const FALLBACK_TAXONOMY: TaxonomyResponse ="
    idx = source.index(marker)
    raw_obj = source[idx + len(marker) :].strip().rstrip(";")
    seed = TaxonomyResponse(**json.loads(re.sub(r",(\s*[\]}])", r"\1", raw_obj)))
    backend = get_ui_taxonomy()

    assert seed.taxonomy_version == backend.taxonomy_version
    assert set(seed.brands).issubset(backend.brands)
    for brand, series_list in seed.series_by_brand.items():
        assert brand in backend.series_by_brand
        if not backend.series_by_brand[brand]:
            assert series_list == []
        else:
            assert set(series_list).issubset(backend.series_by_brand[brand])

    backend_cpus = {c.name: c for c in backend.cpu_tiers}
    for cpu in seed.cpu_tiers:
        assert backend_cpus.get(cpu.name) == cpu

    assert set(seed.dedicated_gpus).issubset(backend.dedicated_gpus)
    assert set(seed.integrated_gpus).issubset(backend.integrated_gpus)
    assert set(seed.ram_options_gb).issubset(backend.ram_options_gb)
    assert set(seed.ssd_options_gb).issubset(backend.ssd_options_gb)
    assert seed.hdd_options_gb == backend.hdd_options_gb

    backend_res = {r.name: r for r in backend.resolutions}
    for res in seed.resolutions:
        assert backend_res.get(res.name) == res
