from __future__ import annotations

import asyncio
import html
import os
from typing import Any

import gradio as gr
import httpx
from fastapi import FastAPI
from gradio.components.base import Component

from serving.schemas import TaxonomyResponse, get_ui_taxonomy

# shortcut: shield Gradio ABC components from zope.interface ClassProvides descriptor when scrapy is imported in the same process
Component.__provides__ = None

NONE_SERIES = "__NONE__"

ORIGIN_CHOICES: list[tuple[str, str]] = [
    ("Không rõ", "unknown"),
    ("Chính hãng VN", "chinh_hang"),
    ("Xách tay", "xach_tay"),
]

REGION_CHOICES: list[tuple[str, str]] = [
    ("TP. Hồ Chí Minh", "hcm"),
    ("Hà Nội", "hanoi"),
    ("Đà Nẵng", "da_nang"),
    ("Đô thị loại 2 (Hải Phòng, Cần Thơ, Bình Dương...)", "tier_2"),
    ("Tỉnh / Thành khác", "other"),
]

DEFAULT_FORM = {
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
    "is_like_new": False,
    "has_bundle": False,
    "is_repaired": False,
    "is_touch": False,
    "origin_type": "unknown",
    "region_group": "hcm",
    "hdd_gb": 0,
    "asking_price_million": None,
}

QUICK_PRESETS: list[list[Any]] = [
    # [brand, series, cpu_tier, cpu_gen, gpu_chip, ram_gb, ssd_gb, screen_size_inch, resolution,
    #  has_warranty, is_like_new, has_bundle, is_repaired, is_touch, origin_type, region_group, hdd_gb, asking_price_million]
    [
        "Apple", "MacBook Pro", "Apple M3 Pro", 3, "Apple Silicon GPU",
        18, 512, 14.2, "3K",
        True, True, True, False, False, "chinh_hang", "hcm", 0, 36.5,
    ],
    [
        "ASUS", "TUF Gaming", "Core i7", 13, "NVIDIA GeForce RTX 4060",
        16, 512, 15.6, "FHD",
        True, False, True, False, False, "chinh_hang", "hanoi", 0, 21.5,
    ],
    [
        "Lenovo", "ThinkPad", "Core i5", 12, "Intel Iris Xe Graphics",
        16, 512, 14.0, "FHD",
        False, True, False, False, False, "xach_tay", "hcm", 0, 12.8,
    ],
    [
        "Acer", "Aspire", "Core i3", 11, "Intel Graphics",
        8, 256, 15.6, "FHD",
        False, False, False, False, False, "chinh_hang", "tier_2", 0, 6.2,
    ],
]


def format_vnd(amount: float | int) -> str:
    return f"{int(round(amount)):,}".replace(",", ".") + " ₫"


def _storage_label(gb: int, is_hdd: bool = False) -> str:
    if is_hdd and gb == 0:
        return "Không có HDD (0 GB)"
    if gb >= 1024 and gb % 1024 == 0:
        return f"{gb // 1024} TB ({gb} GB)"
    return f"{gb} GB"


def _make_client(fastapi_app: FastAPI | None) -> httpx.AsyncClient:
    base_url = os.getenv("SERVING_API_BASE_URL")
    if base_url or fastapi_app is None:
        return httpx.AsyncClient(base_url=base_url or "http://127.0.0.1:8000", timeout=5.0)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fastapi_app),
        base_url="http://internal",
        timeout=5.0,
    )


def get_series_choices(tax: dict[str, Any], brand: str) -> list[tuple[str, str]]:
    series_list = tax.get("series_by_brand", {}).get(brand, [])
    return [(s, s) for s in series_list] + [("Không rõ / Dòng khác", NONE_SERIES)]


def get_cpu_choices(tax: dict[str, Any], brand: str) -> list[str]:
    tiers = tax.get("cpu_tiers", [])
    if brand == "Apple":
        apple_cpus = [t["name"] for t in tiers if t["brand"] == "Apple"]
        intel_mac_cpus = [
            t["name"] for t in tiers if t["brand"] == "Intel" and t["name"].startswith("Core i")
        ]
        return apple_cpus + intel_mac_cpus
    return [t["name"] for t in tiers if t["brand"] != "Apple"]


def get_gpu_choices(tax: dict[str, Any], brand: str) -> list[str]:
    if brand == "Apple":
        allowed = {"Apple Silicon GPU", "Intel Iris Xe Graphics", "Intel Graphics"}
        return [g for g in tax.get("integrated_gpus", []) if g in allowed]
    return list(tax.get("dedicated_gpus", [])) + [
        g for g in tax.get("integrated_gpus", []) if g != "Apple Silicon GPU"
    ]


def _default_gpu_for_cpu(brand: str, cpu_tier: str, valid_gpus: list[str]) -> str:
    low = (cpu_tier or "").lower()
    if brand == "Apple":
        preferred = "Apple Silicon GPU" if low.startswith("apple") else "Intel Iris Xe Graphics"
    elif "ryzen" in low:
        preferred = "AMD Radeon Graphics"
    elif "snapdragon" in low:
        preferred = "Qualcomm Adreno"
    elif "ultra" in low:
        preferred = "Intel Arc Graphics"
    else:
        preferred = "Intel Iris Xe Graphics"
    return preferred if preferred in valid_gpus else (valid_gpus[0] if valid_gpus else "")


def resolve_cpu_gen(
    tax: dict[str, Any], cpu_tier: str, current_gen: float | int | None, force_default: bool = False
) -> tuple[int, bool]:
    meta = next((t for t in tax.get("cpu_tiers", []) if t["name"] == cpu_tier), None)
    if meta is None:
        return 12, True
    if meta.get("locked_gen") is not None:
        return int(meta["locked_gen"]), False

    default_gen = int(meta["default_gen"])
    if force_default or current_gen is None:
        return default_gen, True
    gen_int = int(round(float(current_gen)))
    low = cpu_tier.lower()
    if not (1 <= gen_int <= 16):
        return default_gen, True
    if "ryzen" in low and gen_int > 9:
        return default_gen, True
    if low.startswith("core i") and gen_int < 6:
        return default_gen, True
    return gen_int, True


def on_brand_change(
    brand: str | None,
    series: str | None,
    cpu_tier: str | None,
    cpu_gen: float | int | None,
    gpu_chip: str | None,
    tax: dict[str, Any] | None,
) -> tuple[Any, Any, Any, Any]:
    tax_data = tax or get_ui_taxonomy().model_dump()
    safe_brand = brand or DEFAULT_FORM["brand"]

    series_choices = get_series_choices(tax_data, safe_brand)
    brand_series_only = {val for _, val in series_choices if val != NONE_SERIES}
    valid_series_vals = brand_series_only | {NONE_SERIES}
    new_series = series if series in valid_series_vals else series_choices[0][1]

    cpu_choices = get_cpu_choices(tax_data, safe_brand)
    switched_into_apple = safe_brand == "Apple" and series not in brand_series_only
    cpu_kept = (cpu_tier in cpu_choices) and not (
        switched_into_apple and not (cpu_tier or "").startswith("Apple")
    )
    default_cpu = "Apple M3" if safe_brand == "Apple" else "Core i5"
    fallback_cpu = default_cpu if default_cpu in cpu_choices else cpu_choices[0]
    new_cpu = cpu_tier if cpu_kept else fallback_cpu

    new_gen, gen_interactive = resolve_cpu_gen(
        tax_data, new_cpu, cpu_gen, force_default=not cpu_kept
    )

    gpu_choices = get_gpu_choices(tax_data, safe_brand)
    if gpu_chip in gpu_choices and not (
        safe_brand == "Apple"
        and new_cpu.startswith("Apple")
        and gpu_chip != "Apple Silicon GPU"
    ):
        new_gpu = gpu_chip
    else:
        new_gpu = _default_gpu_for_cpu(safe_brand, new_cpu, gpu_choices)

    return (
        gr.update(choices=series_choices, value=new_series),
        gr.update(choices=cpu_choices, value=new_cpu),
        gr.update(value=new_gen, interactive=gen_interactive),
        gr.update(choices=gpu_choices, value=new_gpu),
    )


def on_cpu_change(
    brand: str | None,
    cpu_tier: str | None,
    cpu_gen: float | int | None,
    gpu_chip: str | None,
    tax: dict[str, Any] | None,
) -> tuple[Any, Any]:
    tax_data = tax or get_ui_taxonomy().model_dump()
    safe_brand = brand or DEFAULT_FORM["brand"]
    safe_cpu = cpu_tier or DEFAULT_FORM["cpu_tier"]

    new_gen, gen_interactive = resolve_cpu_gen(tax_data, safe_cpu, cpu_gen, force_default=False)
    gpu_choices = get_gpu_choices(tax_data, safe_brand)

    if safe_brand == "Apple":
        expected_gpu = (
            "Apple Silicon GPU" if safe_cpu.startswith("Apple") else "Intel Iris Xe Graphics"
        )
        new_gpu = expected_gpu if expected_gpu in gpu_choices else gpu_choices[0]
    elif gpu_chip in gpu_choices:
        new_gpu = gpu_chip
    else:
        new_gpu = _default_gpu_for_cpu(safe_brand, safe_cpu, gpu_choices)

    return (
        gr.update(value=new_gen, interactive=gen_interactive),
        gr.update(choices=gpu_choices, value=new_gpu),
    )


def render_status_banner(message: str) -> str:
    safe_msg = html.escape(message)
    return f"""
    <div style="padding:12px 16px;border-radius:10px;background:#fef2f2;border:1px solid #f87171;
                color:#991b1b;font-weight:600;display:flex;align-items:center;gap:10px;margin-bottom:8px;">
        <span style="font-size:1.2rem;">⚠️</span>
        <span>{safe_msg}</span>
    </div>
    """


def render_empty_card() -> str:
    return """
    <div style="border:1px dashed var(--border-color-primary, #cbd5e1);border-radius:14px;padding:36px 24px;
                text-align:center;background:var(--block-background-fill, #f8fafc);min-height:280px;
                display:flex;flex-direction:column;justify-content:center;align-items:center;gap:10px;">
        <div style="font-size:2.2rem;">💻</div>
        <div style="font-size:1.1rem;font-weight:700;color:var(--body-text-color, #1e293b);">
            Sẵn sàng thẩm định giá laptop cũ
        </div>
        <div style="font-size:0.92rem;color:var(--body-text-color-subdued, #64748b);max-width:360px;line-height:1.5;">
            Chọn cấu hình ở cột trái (hoặc bấm nhanh 1 mẫu bên dưới), nhập thêm <b>Giá đang rao</b> nếu muốn kiểm tra độ hời, rồi nhấn <b>Định giá ngay</b>.
        </div>
    </div>
    """


def render_valuation_card(
    predicted_vnd: int,
    fair_min_vnd: int,
    fair_max_vnd: int,
    asking_price_million: float | int | None = None,
) -> str:
    scale_min = max(0.0, fair_min_vnd * 0.75)
    scale_max = max(fair_max_vnd * 1.25, scale_min + 1_000_000.0)
    span = scale_max - scale_min

    def _pct(val: float) -> float:
        return max(2.0, min(98.0, (val - scale_min) / span * 100.0))

    fair_left = _pct(fair_min_vnd)
    fair_right = _pct(fair_max_vnd)
    fair_width = max(4.0, fair_right - fair_left)
    pred_pos = _pct(predicted_vnd)

    marker_html = ""
    deal_section_html = ""
    if asking_price_million is not None and float(asking_price_million) > 0:
        ask_vnd = int(round(float(asking_price_million) * 1_000_000))
        ask_pos = _pct(ask_vnd)
        diff_pct = ((ask_vnd - predicted_vnd) / predicted_vnd * 100.0) if predicted_vnd > 0 else 0.0
        diff_str = f"{diff_pct:+.1f}%"

        if ask_vnd < fair_min_vnd:
            verdict, badge_bg, badge_fg, pin_color = "Giá hời", "#dcfce7", "#166534", "#16a34a"
            advice = "Thấp hơn vùng giá hợp lý — cơ hội mua tốt (nên kiểm tra kỹ ngoại hình & lịch sử sửa chữa)."
        elif ask_vnd <= fair_max_vnd:
            verdict, badge_bg, badge_fg, pin_color = "Giá hợp lý", "#dbeafe", "#1e40af", "#2563eb"
            advice = "Nằm trong biên độ giao dịch công bằng trên thị trường C2C."
        else:
            verdict, badge_bg, badge_fg, pin_color = "Giá cao", "#fee2e2", "#991b1b", "#dc2626"
            advice = "Vượt cận trên vùng giá hợp lý — nên thương lượng giảm về khoảng đề xuất."

        marker_html = f"""
        <div title="Giá rao: {format_vnd(ask_vnd)}"
             style="position:absolute;left:{ask_pos:.2f}%;top:-6px;transform:translateX(-50%);
                    width:22px;height:22px;border-radius:50%;background:{pin_color};
                    border:3px solid #ffffff;box-shadow:0 2px 6px rgba(0,0,0,0.3);z-index:3;">
        </div>
        """
        deal_section_html = f"""
        <div style="margin-top:20px;padding:14px 16px;border-radius:10px;background:{badge_bg};
                    color:{badge_fg};border:1px solid {pin_color}40;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div style="font-weight:800;font-size:1.05rem;">
                    🏷️ Kết luận Deal Checker: {verdict}
                </div>
                <div style="font-weight:700;font-size:0.95rem;background:rgba(255,255,255,0.75);
                            padding:3px 10px;border-radius:999px;">
                    Giá rao: {format_vnd(ask_vnd)} ({diff_str} so với giá đề xuất)
                </div>
            </div>
            <div style="margin-top:6px;font-size:0.88rem;opacity:0.92;">
                {advice}
            </div>
        </div>
        """

    return f"""
    <div style="border:1px solid var(--border-color-primary, #e2e8f0);border-radius:14px;padding:24px;
                background:var(--block-background-fill, #ffffff);box-shadow:0 4px 14px rgba(15,23,42,0.06);">
        <div style="font-size:0.82rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;
                    color:var(--body-text-color-subdued, #64748b);">
            Giá đề xuất hợp lý
        </div>
        <div style="font-size:2.35rem;font-weight:800;color:#2563eb;margin:6px 0 18px 0;line-height:1.15;">
            {format_vnd(predicted_vnd)}
        </div>

        <div style="font-size:0.88rem;font-weight:600;color:var(--body-text-color, #334155);margin-bottom:10px;">
            Dải giá giao dịch hợp lý (Fair Market Range)
        </div>

        <div style="position:relative;height:10px;border-radius:999px;background:#e2e8f0;margin:14px 0 10px 0;">
            <div style="position:absolute;left:{fair_left:.2f}%;width:{fair_width:.2f}%;top:0;bottom:0;
                        border-radius:999px;background:linear-gradient(90deg,#60a5fa,#2563eb);">
            </div>
            <div title="Giá đề xuất: {format_vnd(predicted_vnd)}"
                 style="position:absolute;left:{pred_pos:.2f}%;top:-3px;transform:translateX(-50%);
                        width:4px;height:16px;border-radius:2px;background:#0f172a;z-index:2;">
            </div>
            {marker_html}
        </div>

        <div style="display:flex;justify-content:space-between;font-size:0.86rem;
                    color:var(--body-text-color-subdued, #475569);font-weight:600;">
            <span>Cận dưới: {format_vnd(fair_min_vnd)}</span>
            <span>Cận trên: {format_vnd(fair_max_vnd)}</span>
        </div>

        {deal_section_html}
    </div>
    """


def format_metadata_footer(meta: dict[str, Any] | None, fallback_version: str = "unknown") -> str:
    if not meta:
        return (
            f"**Độ tin cậy & Phiên bản**: Từ điển chuẩn hóa `v{fallback_version}` · "
            "Trạng thái mô hình: *Chưa tải (Degraded)*"
        )
    tax_ver = meta.get("taxonomy_version", fallback_version)
    metrics = meta.get("test_metrics") or {}
    r2_val = metrics.get("r2_log")
    med_ae = metrics.get("median_ae_vnd")
    r2_str = f"{float(r2_val):.3f}" if r2_val is not None else "N/A"
    med_str = format_vnd(float(med_ae)) if med_ae is not None else "N/A"
    return (
        f"**Độ tin cậy mô hình (CatBoost Regressor)** — "
        f"Từ điển phần cứng: `v{tax_ver}` · "
        f"$R^2_{{\\log}}$: **{r2_str}** · "
        f"Sai số tuyệt đối trung vị ($\\text{{MedianAE}}$): **{med_str}**"
    )


def create_gradio_app(fastapi_app: FastAPI | None = None) -> gr.Blocks:
    seed_tax: TaxonomyResponse = get_ui_taxonomy()
    seed_dict = seed_tax.model_dump()

    init_brand = DEFAULT_FORM["brand"]
    all_series_choices = [
        (s, s) for b in seed_tax.brands for s in seed_tax.series_by_brand.get(b, [])
    ] + [("Không rõ / Dòng khác", NONE_SERIES)]
    all_cpu_choices = [t.name for t in seed_tax.cpu_tiers]
    all_gpu_choices = list(seed_tax.dedicated_gpus) + list(seed_tax.integrated_gpus)
    ram_choices = [(f"{gb} GB", gb) for gb in seed_tax.ram_options_gb]
    ssd_choices = [(_storage_label(gb), gb) for gb in seed_tax.ssd_options_gb]
    hdd_choices = [(_storage_label(gb, is_hdd=True), gb) for gb in seed_tax.hdd_options_gb]
    res_choices = [(f"{r.name} ({r.pixels})", r.name) for r in seed_tax.resolutions]

    async def init_page_state(
        current_brand: str | None,
        current_series: str | None,
        current_cpu: str | None,
        current_gen: float | int | None,
        current_gpu: str | None,
    ) -> tuple[Any, Any, dict[str, Any], str, Any, Any, Any, Any]:
        tax_dict = seed_dict
        healthy = False
        banner_msg = "Mô hình định giá chưa sẵn sàng"
        meta_body: dict[str, Any] | None = None

        try:
            async with _make_client(fastapi_app) as client:
                health_resp, tax_resp, meta_resp = await asyncio.gather(
                    client.get("/health"),
                    client.get("/api/v1/taxonomy"),
                    client.get("/api/v1/metadata"),
                )
            if tax_resp.status_code == 200:
                tax_dict = tax_resp.json()
            if health_resp.status_code == 200 and health_resp.json().get("model_loaded"):
                healthy = True
            if meta_resp.status_code == 200:
                meta_body = meta_resp.json()
        except httpx.HTTPError:
            banner_msg = "Không thể kết nối tới dịch vụ định giá — vui lòng thử tải lại trang."

        banner_upd = (
            gr.update(value="", visible=False)
            if healthy
            else gr.update(value=render_status_banner(banner_msg), visible=True)
        )
        btn_upd = gr.update(interactive=healthy)
        footer_text = format_metadata_footer(
            meta_body, fallback_version=tax_dict.get("taxonomy_version", "unknown")
        )
        series_upd, cpu_upd, gen_upd, gpu_upd = on_brand_change(
            current_brand, current_series, current_cpu, current_gen, current_gpu, tax_dict
        )
        return (
            banner_upd,
            btn_upd,
            tax_dict,
            footer_text,
            series_upd,
            cpu_upd,
            gen_upd,
            gpu_upd,
        )

    async def submit_prediction(
        brand: str,
        series: str | None,
        cpu_tier: str,
        cpu_gen: float | int | None,
        gpu_chip: str,
        ram_gb: int,
        ssd_gb: int,
        screen_size_inch: float,
        resolution: str,
        has_warranty: bool,
        is_like_new: bool,
        has_bundle: bool,
        is_repaired: bool,
        is_touch: bool,
        origin_type: str,
        region_group: str,
        hdd_gb: int,
        asking_price_million: float | int | None,
    ) -> str:
        payload: dict[str, Any] = {
            "brand": brand,
            "series": None if (not series or series == NONE_SERIES) else series,
            "cpu_tier": cpu_tier,
            "cpu_gen": int(round(float(cpu_gen))) if cpu_gen is not None else None,
            "gpu_chip": gpu_chip,
            "ram_gb": int(ram_gb),
            "ssd_gb": int(ssd_gb),
            "screen_size_inch": float(screen_size_inch),
            "resolution": resolution,
            "has_warranty": bool(has_warranty),
            "is_like_new": bool(is_like_new),
            "has_bundle": bool(has_bundle),
            "is_repaired": bool(is_repaired),
            "touch_sensitive": "touch" if is_touch else "no_touch",
            "origin_type": origin_type,
            "region_group": region_group,
            "hdd_gb": int(hdd_gb),
            "seller_sold_count": 0,
        }

        try:
            async with _make_client(fastapi_app) as client:
                resp = await client.post("/api/v1/predictions", json=payload)
        except httpx.TimeoutException as exc:
            raise gr.Error("Máy chủ phản hồi quá thời gian chờ (5s). Vui lòng thử lại.") from exc
        except httpx.RequestError as exc:
            raise gr.Error("Mất kết nối tới máy chủ định giá. Vui lòng thử lại sau.") from exc

        if resp.status_code == 503:
            raise gr.Error("Mô hình định giá chưa sẵn sàng (503).")
        if resp.status_code == 422:
            detail = resp.json().get("detail", "Thông số cấu hình không tương thích.")
            if isinstance(detail, list) and detail:
                detail = detail[0].get("msg", str(detail))
            raise gr.Error(f"Dữ liệu đầu vào chưa hợp lệ: {detail}")
        if resp.status_code >= 400:
            raise gr.Error(f"Lỗi hệ thống ({resp.status_code}). Vui lòng thử lại.")

        data = resp.json()
        return render_valuation_card(
            predicted_vnd=data["predicted_price_vnd"],
            fair_min_vnd=data["fair_price_min_vnd"],
            fair_max_vnd=data["fair_price_max_vnd"],
            asking_price_million=asking_price_million,
        )

    def reset_form(tax: dict[str, Any] | None) -> tuple[Any, ...]:
        tax_data = tax or seed_dict
        b = DEFAULT_FORM["brand"]
        return (
            b,
            gr.update(choices=get_series_choices(tax_data, b), value=DEFAULT_FORM["series"]),
            gr.update(choices=get_cpu_choices(tax_data, b), value=DEFAULT_FORM["cpu_tier"]),
            gr.update(value=DEFAULT_FORM["cpu_gen"], interactive=True),
            gr.update(choices=get_gpu_choices(tax_data, b), value=DEFAULT_FORM["gpu_chip"]),
            DEFAULT_FORM["ram_gb"],
            DEFAULT_FORM["ssd_gb"],
            DEFAULT_FORM["screen_size_inch"],
            DEFAULT_FORM["resolution"],
            DEFAULT_FORM["has_warranty"],
            DEFAULT_FORM["is_like_new"],
            DEFAULT_FORM["has_bundle"],
            DEFAULT_FORM["is_repaired"],
            DEFAULT_FORM["is_touch"],
            DEFAULT_FORM["origin_type"],
            DEFAULT_FORM["region_group"],
            DEFAULT_FORM["hdd_gb"],
            DEFAULT_FORM["asking_price_million"],
            render_empty_card(),
        )

    # Keep full taxonomy in server-side Dropdown.choices so Gradio preprocess accepts
    # dynamically cascaded selections without needing allow_custom_value=True; demo.load
    # immediately filters visible client choices for the initial brand.
    with gr.Blocks(title="Định Giá Laptop Cũ — AI Valuation", analytics_enabled=False) as demo:
        taxonomy_state = gr.State(seed_dict)

        gr.Markdown(
            "## 💻 Hệ Thống Định Giá & Thẩm Định Tin Đăng Laptop Cũ\n"
            "Ước lượng mức giá công bằng (Fair Market Value) và kiểm tra độ hời tin đăng theo thời gian thực."
        )
        status_banner = gr.HTML(value="", visible=False)

        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                gr.Markdown("### 1. Cấu hình phần cứng cốt lõi")
                with gr.Row():
                    brand_in = gr.Dropdown(
                        choices=seed_tax.brands,
                        value=init_brand,
                        label="Hãng sản xuất (Brand)",
                    )
                    series_in = gr.Dropdown(
                        choices=all_series_choices,
                        value=DEFAULT_FORM["series"],
                        label="Dòng máy (Series)",
                    )
                with gr.Row():
                    cpu_tier_in = gr.Dropdown(
                        choices=all_cpu_choices,
                        value=DEFAULT_FORM["cpu_tier"],
                        label="Dòng CPU",
                    )
                    cpu_gen_in = gr.Number(
                        value=DEFAULT_FORM["cpu_gen"],
                        minimum=1,
                        maximum=16,
                        step=1,
                        precision=0,
                        label="Thế hệ CPU (Gen)",
                    )
                gpu_chip_in = gr.Dropdown(
                    choices=all_gpu_choices,
                    value=DEFAULT_FORM["gpu_chip"],
                    label="Card đồ họa (GPU)",
                )
                with gr.Row():
                    ram_gb_in = gr.Dropdown(
                        choices=ram_choices,
                        value=DEFAULT_FORM["ram_gb"],
                        label="Dung lượng RAM",
                    )
                    ssd_gb_in = gr.Dropdown(
                        choices=ssd_choices,
                        value=DEFAULT_FORM["ssd_gb"],
                        label="Ổ cứng SSD",
                    )
                with gr.Row():
                    screen_in = gr.Slider(
                        minimum=10.0,
                        maximum=18.5,
                        step=0.1,
                        value=DEFAULT_FORM["screen_size_inch"],
                        label="Kích thước màn hình (inch)",
                    )
                    resolution_in = gr.Dropdown(
                        choices=res_choices,
                        value=DEFAULT_FORM["resolution"],
                        label="Độ phân giải",
                    )

                with gr.Accordion("Tình trạng máy & Khu vực giao dịch (Tùy chọn)", open=False):
                    with gr.Row():
                        has_warranty_in = gr.Checkbox(
                            value=DEFAULT_FORM["has_warranty"], label="Còn bảo hành"
                        )
                        is_like_new_in = gr.Checkbox(
                            value=DEFAULT_FORM["is_like_new"], label="Đẹp như mới (Like New 99%)"
                        )
                    with gr.Row():
                        has_bundle_in = gr.Checkbox(
                            value=DEFAULT_FORM["has_bundle"], label="Kèm phụ kiện / quà tặng"
                        )
                        is_repaired_in = gr.Checkbox(
                            value=DEFAULT_FORM["is_repaired"], label="Đã từng sửa chữa"
                        )
                        is_touch_in = gr.Checkbox(
                            value=DEFAULT_FORM["is_touch"], label="Màn hình cảm ứng"
                        )
                    with gr.Row():
                        origin_in = gr.Dropdown(
                            choices=ORIGIN_CHOICES,
                            value=DEFAULT_FORM["origin_type"],
                            label="Nguồn gốc máy",
                        )
                        region_in = gr.Dropdown(
                            choices=REGION_CHOICES,
                            value=DEFAULT_FORM["region_group"],
                            label="Khu vực giao dịch",
                        )
                    hdd_gb_in = gr.Dropdown(
                        choices=hdd_choices,
                        value=DEFAULT_FORM["hdd_gb"],
                        label="Ổ cứng phụ HDD",
                    )

                asking_price_in = gr.Number(
                    value=DEFAULT_FORM["asking_price_million"],
                    minimum=0.1,
                    maximum=500.0,
                    step=0.1,
                    label="Thẩm định tin đăng — Giá đang rao / Giá muốn bán (Triệu VNĐ, tùy chọn)",
                    placeholder="Ví dụ: 15.5 (tương đương 15.500.000 ₫)",
                )

                with gr.Row():
                    predict_btn = gr.Button("🔍 Định giá ngay", variant="primary", scale=3)
                    reset_btn = gr.Button("↺ Đặt lại", variant="secondary", scale=1)

            with gr.Column(scale=5):
                gr.Markdown("### 2. Kết quả định giá & Deal Checker")
                valuation_card = gr.HTML(value=render_empty_card())

        all_form_inputs = [
            brand_in,
            series_in,
            cpu_tier_in,
            cpu_gen_in,
            gpu_chip_in,
            ram_gb_in,
            ssd_gb_in,
            screen_in,
            resolution_in,
            has_warranty_in,
            is_like_new_in,
            has_bundle_in,
            is_repaired_in,
            is_touch_in,
            origin_in,
            region_in,
            hdd_gb_in,
            asking_price_in,
        ]

        gr.Markdown("### 3. Cấu hình mẫu thử nhanh (Quick Presets)")
        gr.Examples(
            examples=QUICK_PRESETS,
            example_labels=[
                "🍎 MacBook Pro M3 Pro (18GB / 512GB / Rao 36.5tr)",
                "🎮 Gaming ASUS TUF RTX 4060 (i7 Gen 13 / Rao 21.5tr)",
                "💼 Lenovo ThinkPad i5 Gen 12 (16GB / 512GB / Rao 12.8tr)",
                "🎓 Laptop Sinh viên Acer Aspire i3 (8GB / 256GB / Rao 6.2tr)",
            ],
            inputs=all_form_inputs,
            label="Chọn 1 mẫu phổ biến để tự động điền toàn bộ cấu hình:",
        )

        footer_md = gr.Markdown(
            value=format_metadata_footer(None, fallback_version=seed_tax.taxonomy_version),
            latex_delimiters=[{"left": "$", "right": "$", "display": False}],
        )

        brand_in.change(
            fn=on_brand_change,
            inputs=[brand_in, series_in, cpu_tier_in, cpu_gen_in, gpu_chip_in, taxonomy_state],
            outputs=[series_in, cpu_tier_in, cpu_gen_in, gpu_chip_in],
        )
        cpu_tier_in.change(
            fn=on_cpu_change,
            inputs=[brand_in, cpu_tier_in, cpu_gen_in, gpu_chip_in, taxonomy_state],
            outputs=[cpu_gen_in, gpu_chip_in],
        )
        predict_btn.click(
            fn=submit_prediction,
            inputs=all_form_inputs,
            outputs=[valuation_card],
        )
        reset_btn.click(
            fn=reset_form,
            inputs=[taxonomy_state],
            outputs=[*all_form_inputs, valuation_card],
        )
        demo.load(
            fn=init_page_state,
            inputs=[brand_in, series_in, cpu_tier_in, cpu_gen_in, gpu_chip_in],
            outputs=[
                status_banner,
                predict_btn,
                taxonomy_state,
                footer_md,
                series_in,
                cpu_tier_in,
                cpu_gen_in,
                gpu_chip_in,
            ],
        )

    return demo
