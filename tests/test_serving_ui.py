from __future__ import annotations

import asyncio

import gradio as gr
import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from fastapi.testclient import TestClient

from serving.app import app, gradio_demo
from serving.ui import (
    NONE_SERIES,
    QUICK_PRESETS,
    format_metadata_footer,
    format_vnd,
    on_brand_change,
    on_cpu_change,
    render_valuation_card,
)
from src.ml.artifacts import save_model_artifacts
from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS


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
        "test_metrics": {
            "r2_log": 0.864,
            "median_ae_vnd": 1_297_000.0,
            "rel_error_p80": 0.15,
        },
    }
    save_model_artifacts(model, str(tmp_path), meta, list(FEATURE_COLS))
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_taxonomy_endpoint_works_even_in_degraded_mode(tmp_path, monkeypatch):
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

        ui_resp = client.get("/ui/")
        assert ui_resp.status_code == 200

        root_resp = client.get("/", follow_redirects=False)
        assert root_resp.status_code in (302, 307)
        assert root_resp.headers["location"].endswith("/ui")


def test_cascading_brand_and_cpu_rules_block_invalid_combinations():
    # Switch from Lenovo/Core i5 to Apple -> hides AMD/NVIDIA, locks M-series cpu_gen
    series_u, cpu_u, gen_u, gpu_u = on_brand_change(
        "Apple", "ThinkPad", "Core i5", 12, "NVIDIA GeForce RTX 4060", None
    )
    apple_series = [val for _, val in series_u["choices"]]
    assert "ThinkPad" not in apple_series
    assert "MacBook Air" in apple_series
    assert NONE_SERIES in apple_series
    assert all("Ryzen" not in c and "Snapdragon" not in c for c in cpu_u["choices"])
    assert all("RTX" not in g and "Radeon" not in g for g in gpu_u["choices"])
    assert gpu_u["value"] == "Apple Silicon GPU"
    assert gen_u["interactive"] is False

    # Switch to Masstel (no series) -> defaults cleanly to NONE_SERIES
    m_series_u, m_cpu_u, m_gen_u, m_gpu_u = on_brand_change(
        "Masstel", "MacBook Pro", "Apple M3", 3, "Apple Silicon GPU", None
    )
    assert m_series_u["value"] == NONE_SERIES
    assert all(not c.startswith("Apple") for c in m_cpu_u["choices"])
    assert "Apple Silicon GPU" not in m_gpu_u["choices"]
    assert m_gen_u["value"] == 12
    assert m_gen_u["interactive"] is True

    # CPU rules: Apple A18 Pro & Core Ultra lock cpu_gen, Core i5 unlocks cpu_gen
    gen_a18, _ = on_cpu_change("Apple", "Apple A18 Pro", 12, "Apple Silicon GPU", None)
    assert gen_a18["value"] == 1
    assert gen_a18["interactive"] is False

    gen_ultra, _ = on_cpu_change("ASUS", "Core Ultra 7", 12, "Intel Arc Graphics", None)
    assert gen_ultra["value"] == 14
    assert gen_ultra["interactive"] is False

    gen_i5, _ = on_cpu_change("Dell", "Core i5", 13, "Intel Iris Xe Graphics", None)
    assert gen_i5["value"] == 13
    assert gen_i5["interactive"] is True

    # Presets preservation: valid preset values are NOT overwritten by on_brand_change
    p_series, p_cpu, p_gen, p_gpu = on_brand_change(
        "ASUS", "TUF Gaming", "Core i7", 13, "NVIDIA GeForce RTX 4060", None
    )
    assert p_series["value"] == "TUF Gaming"
    assert p_cpu["value"] == "Core i7"
    assert p_gen["value"] == 13
    assert p_gpu["value"] == "NVIDIA GeForce RTX 4060"


def test_valuation_card_and_deal_checker_verdicts():
    assert format_vnd(19_922_000) == "19.922.000 ₫"

    no_ask_html = render_valuation_card(20_000_000, 17_000_000, 23_000_000, None)
    assert "20.000.000 ₫" in no_ask_html
    assert "17.000.000 ₫" in no_ask_html
    assert "23.000.000 ₫" in no_ask_html
    assert "Kết luận Deal Checker" not in no_ask_html

    good_html = render_valuation_card(20_000_000, 17_000_000, 23_000_000, 15.5)
    assert "Giá hời" in good_html
    assert "15.500.000 ₫" in good_html
    assert "-22.5%" in good_html

    fair_html = render_valuation_card(20_000_000, 17_000_000, 23_000_000, 19.5)
    assert "Giá hợp lý" in fair_html
    assert "-2.5%" in fair_html

    high_html = render_valuation_card(20_000_000, 17_000_000, 23_000_000, 25.0)
    assert "Giá cao" in high_html
    assert "+25.0%" in high_html


def test_metadata_footer_formatting():
    degraded_md = format_metadata_footer(None, fallback_version="1.1.0")
    assert "v1.1.0" in degraded_md
    assert "Degraded" in degraded_md

    ok_md = format_metadata_footer(
        {
            "taxonomy_version": "1.1.0",
            "test_metrics": {"r2_log": 0.8639, "median_ae_vnd": 1_296_612.5},
        }
    )
    assert "v1.1.0" in ok_md
    assert "0.864" in ok_md
    assert "1.296.612 ₫" in ok_md


def test_gradio_handlers_end_to_end_and_presets(ready_model_dir):
    fns = {fn.fn.__name__: fn.fn for fn in gradio_demo.fns.values()}
    init_fn = fns["init_page_state"]
    submit_fn = fns["submit_prediction"]

    with TestClient(app):
        (
            banner_u,
            btn_u,
            tax_dict,
            footer_md,
            series_u,
            cpu_u,
            gen_u,
            gpu_u,
        ) = asyncio.run(
            init_page_state_call(
                init_fn, "Lenovo", "ThinkPad", "Core i5", 12, "Intel Iris Xe Graphics"
            )
        )
        assert banner_u["visible"] is False
        assert btn_u["interactive"] is True
        assert "0.864" in footer_md
        assert "1.297.000 ₫" in footer_md
        assert len(tax_dict["brands"]) == 17
        assert all(not c.startswith("Apple") for c in cpu_u["choices"])
        assert "Apple Silicon GPU" not in gpu_u["choices"]
        assert "ThinkPad" in [v for _, v in series_u["choices"]]
        assert gen_u["value"] == 12

        for preset in QUICK_PRESETS:
            card_html = asyncio.run(submit_fn(*preset))
            assert "Giá đề xuất hợp lý" in card_html
            assert "Kết luận Deal Checker" in card_html


def test_gradio_degraded_banner_and_error_on_503(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_MODEL_DIR", str(tmp_path / "missing"))
    fns = {fn.fn.__name__: fn.fn for fn in gradio_demo.fns.values()}
    init_fn = fns["init_page_state"]
    submit_fn = fns["submit_prediction"]

    with TestClient(app):
        banner_u, btn_u, _, _, _, _, _, _ = asyncio.run(
            init_page_state_call(
                init_fn, "Lenovo", "ThinkPad", "Core i5", 12, "Intel Iris Xe Graphics"
            )
        )
        assert banner_u["visible"] is True
        assert "Mô hình định giá chưa sẵn sàng" in banner_u["value"]
        assert btn_u["interactive"] is False

        with pytest.raises(gr.Error):
            asyncio.run(submit_fn(*QUICK_PRESETS[0]))


async def init_page_state_call(fn, *args):
    return await fn(*args)
