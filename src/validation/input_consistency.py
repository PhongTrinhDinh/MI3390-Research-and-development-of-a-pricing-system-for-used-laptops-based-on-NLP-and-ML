from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Mapping

NON_LAPTOP_CATEGORIES: frozenset[str] = frozenset(
    {"Monitor", "Mini PC", "Workstation PC", "All-in-One"}
)
NON_LAPTOP_RESOLUTIONS: frozenset[str] = frozenset({"5K"})
APPLE_EXCLUSIVE_RAM_GB: frozenset[int] = frozenset({18, 36})
HIGH_END_GPU_TIERS: frozenset[str] = frozenset({"3080", "4070", "4080", "4090"})

PRICE_SPEC_FLOORS_VND: dict[str, float] = {
    "high_end_dgpu_or_m3_plus": 8_000_000.0,
    "rtx_or_apple_m_or_ultra": 4_500_000.0,
    "high_ram_or_1tb_ssd": 3_500_000.0,
}

_ULTRABOOK_OR_THIN_CATEGORIES = frozenset(
    {
        "Ultrabook",
        "Entry Ultrabook",
        "Premium Ultrabook",
        "Flagship Ultrabook",
        "Executive Ultrabook",
        "Thin & Light Ultrabook",
        "Ultra Lightweight",
        "Fashion Ultrabook",
        "Ultra-portable",
        "2-in-1 Tablet / Laptop",
        "2-in-1 / Premium",
        "Premium / 2-in-1",
    }
)

_DEFAULT_DICT_PATH = Path(__file__).resolve().parent.parent.parent / "docs" / "taxonomy_dictionary.json"


@dataclass(frozen=True)
class ContradictionIssue:
    code: str
    tier: Literal["hard", "soft"]
    field: str
    message: str


@lru_cache(maxsize=4)
def _load_taxonomy_tables(dict_path: str) -> dict[str, Any]:
    raw = json.loads(Path(dict_path).read_text(encoding="utf-8"))
    series_meta: dict[str, dict[str, str]] = {
        s["canonical_name"]: {"brand": s["brand"], "category": s["category"]}
        for s in raw.get("series", [])
    }
    cpu_tier_brand: dict[str, str] = {
        t["canonical_name"]: t["brand"]
        for t in raw.get("cpu", {}).get("tiers", [])
    }
    dedicated_gpus: frozenset[str] = frozenset(
        g["canonical_name"] for g in raw.get("gpu", {}).get("dedicated_chips", [])
    )
    integrated_gpus: frozenset[str] = frozenset(
        g["canonical_name"] for g in raw.get("gpu", {}).get("integrated_chips", [])
    )
    return {
        "series_meta": series_meta,
        "cpu_tier_brand": cpu_tier_brand,
        "dedicated_gpus": dedicated_gpus,
        "integrated_gpus": integrated_gpus,
    }


def _get_tables() -> dict[str, Any]:
    return _load_taxonomy_tables(os.getenv("TAXONOMY_DICT_PATH", str(_DEFAULT_DICT_PATH)))


def resolve_cpu_gen_rule(name: str, brand: str | None = None) -> tuple[int | None, int]:
    """Return (locked_gen, default_gen) for a canonical CPU tier."""
    low = name.lower().strip()
    if "ultra" in low:
        return 14, 14
    if re.match(r"^core\s*i[3579]$", low):
        return None, 12
    if re.match(r"^core\s*[357]$", low):
        return 14, 14
    if "ryzen" in low:
        if "ai" in low:
            return 7, 7
        return None, 5
    m_apple = re.match(r"^apple\s*m([1-9])", low)
    if m_apple:
        gen = int(m_apple.group(1))
        return gen, gen
    return 1, 1


def _to_enum_str(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def _to_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) else num


def _to_optional_int(value: Any) -> int | None:
    num = _to_optional_float(value)
    return None if num is None else int(num)


def evaluate_online_input(data: Mapping[str, Any]) -> list[ContradictionIssue]:
    """Validate structured online prediction inputs for Hard and Soft contradictions."""
    tables = _get_tables()
    series_meta: dict[str, dict[str, str]] = tables["series_meta"]
    cpu_tier_brand: dict[str, str] = tables["cpu_tier_brand"]
    dedicated_gpus: frozenset[str] = tables["dedicated_gpus"]

    brand = _to_enum_str(data.get("brand")) or ""
    series = _to_enum_str(data.get("series"))
    cpu_tier = _to_enum_str(data.get("cpu_tier")) or ""
    cpu_gen = _to_optional_int(data.get("cpu_gen"))
    gpu_chip = _to_enum_str(data.get("gpu_chip")) or ""
    ram_gb = _to_optional_int(data.get("ram_gb"))
    hdd_gb = _to_optional_int(data.get("hdd_gb")) or 0
    screen_size = _to_optional_float(data.get("screen_size_inch"))
    resolution = _to_enum_str(data.get("resolution")) or ""
    touch_sensitive = _to_enum_str(data.get("touch_sensitive")) or "no_touch"
    is_like_new = bool(data.get("is_like_new", False))
    is_repaired = bool(data.get("is_repaired", False))

    cpu_brand = cpu_tier_brand.get(cpu_tier, "")
    cpu_low = cpu_tier.lower()
    gpu_low = gpu_chip.lower()
    is_apple = brand == "Apple"
    is_dedicated_gpu = gpu_chip in dedicated_gpus
    locked_gen, default_gen = resolve_cpu_gen_rule(cpu_tier, cpu_brand)
    eff_gen = cpu_gen if cpu_gen is not None else (10 if is_apple and cpu_brand == "Intel" else default_gen)
    series_category = series_meta.get(series, {}).get("category", "") if series else ""

    issues: list[ContradictionIssue] = []

    # --- Tier 1: Hard contradictions (physically impossible / unsupported) ---
    if series is not None:
        meta = series_meta.get(series)
        if meta is None or meta["category"] in NON_LAPTOP_CATEGORIES or meta["brand"] != brand:
            expected_brand = meta["brand"] if meta else "unknown"
            issues.append(
                ContradictionIssue(
                    code="H1_BRAND_SERIES_MISMATCH",
                    tier="hard",
                    field="series",
                    message=(
                        f"Dòng máy '{series}' không hợp lệ cho hãng '{brand}' "
                        f"(thuộc hãng '{expected_brand}')."
                    ),
                )
            )

    if is_apple:
        is_allowed_apple_cpu = cpu_brand == "Apple" or (
            cpu_brand == "Intel" and bool(re.match(r"^core\s*i[3579]$", cpu_low))
        )
        if not is_allowed_apple_cpu:
            issues.append(
                ContradictionIssue(
                    code="H2_APPLE_CPU_INCOMPATIBLE",
                    tier="hard",
                    field="cpu_tier",
                    message=f"Apple MacBook không sử dụng dòng CPU '{cpu_tier}'.",
                )
            )
    elif cpu_brand == "Apple":
        issues.append(
            ContradictionIssue(
                code="H2_APPLE_CPU_INCOMPATIBLE",
                tier="hard",
                field="cpu_tier",
                message=f"CPU '{cpu_tier}' chỉ dành riêng cho máy Apple.",
            )
        )

    gpu_conflict_msg: str | None = None
    if is_apple and is_dedicated_gpu:
        gpu_conflict_msg = f"Apple MacBook không sử dụng card đồ họa rời '{gpu_chip}'."
    elif cpu_brand == "Apple" and gpu_chip != "Apple Silicon GPU":
        gpu_conflict_msg = f"Chip '{cpu_tier}' chỉ đi kèm 'Apple Silicon GPU', không phải '{gpu_chip}'."
    elif cpu_brand != "Apple" and gpu_chip == "Apple Silicon GPU":
        gpu_conflict_msg = "'Apple Silicon GPU' chỉ dành riêng cho chip Apple Silicon."
    elif cpu_brand == "Qualcomm" and gpu_chip != "Qualcomm Adreno":
        gpu_conflict_msg = f"Chip '{cpu_tier}' chỉ đi kèm 'Qualcomm Adreno', không phải '{gpu_chip}'."
    elif cpu_brand != "Qualcomm" and gpu_chip == "Qualcomm Adreno":
        gpu_conflict_msg = "'Qualcomm Adreno' chỉ dành riêng cho chip Qualcomm Snapdragon."
    elif not is_dedicated_gpu and gpu_chip not in {"Apple Silicon GPU", "Qualcomm Adreno"}:
        if cpu_brand == "Intel" and "radeon" in gpu_low:
            gpu_conflict_msg = f"CPU Intel '{cpu_tier}' không thể ghép với iGPU AMD '{gpu_chip}'."
        elif cpu_brand == "AMD" and "intel" in gpu_low:
            gpu_conflict_msg = f"CPU AMD '{cpu_tier}' không thể ghép với iGPU Intel '{gpu_chip}'."

    if gpu_conflict_msg:
        issues.append(
            ContradictionIssue(
                code="H3_CPU_GPU_VENDOR_CONFLICT",
                tier="hard",
                field="gpu_chip",
                message=gpu_conflict_msg,
            )
        )

    if locked_gen is not None and cpu_gen is not None and cpu_gen != locked_gen:
        issues.append(
            ContradictionIssue(
                code="H4_LOCKED_CPU_GEN_MISMATCH",
                tier="hard",
                field="cpu_gen",
                message=f"CPU '{cpu_tier}' có thế hệ cố định là Gen {locked_gen}, không phải Gen {cpu_gen}.",
            )
        )
    elif is_apple and cpu_brand == "Intel" and cpu_gen is not None and cpu_gen > 10:
        issues.append(
            ContradictionIssue(
                code="H4_INTEL_MAC_MAX_GEN_EXCEEDED",
                tier="hard",
                field="cpu_gen",
                message="Apple MacBook chạy chip Intel chỉ hỗ trợ tối đa tới Gen 10.",
            )
        )

    if is_apple and touch_sensitive == "touch":
        issues.append(
            ContradictionIssue(
                code="H5_APPLE_TOUCHSCREEN_UNSUPPORTED",
                tier="hard",
                field="touch_sensitive",
                message="MacBook không có phiên bản màn hình cảm ứng.",
            )
        )

    if cpu_brand in {"Apple", "Qualcomm"} and hdd_gb > 0:
        issues.append(
            ContradictionIssue(
                code="H6_SOC_SPINNING_HDD_UNSUPPORTED",
                tier="hard",
                field="hdd_gb",
                message=f"Laptop dùng kiến trúc SoC '{cpu_tier}' không hỗ trợ ổ cứng cơ HDD.",
            )
        )

    if ram_gb is not None:
        is_apple_m345_pro_max = bool(re.match(r"^apple\s*m[345]\s+(pro|max)$", cpu_low))
        if ram_gb in APPLE_EXCLUSIVE_RAM_GB and not is_apple_m345_pro_max:
            issues.append(
                ContradictionIssue(
                    code="H7_ARCHITECTURE_RAM_INVALID",
                    tier="hard",
                    field="ram_gb",
                    message=f"Mức RAM {ram_gb} GB chỉ có trên dòng Apple M3/M4/M5 (Pro/Max).",
                )
            )
        elif cpu_tier in {"Apple M1", "Apple A18 Pro"} and ram_gb > 16:
            issues.append(
                ContradictionIssue(
                    code="H7_ARCHITECTURE_RAM_INVALID",
                    tier="hard",
                    field="ram_gb",
                    message=f"Chip '{cpu_tier}' chỉ hỗ trợ tối đa 16 GB RAM.",
                )
            )
        elif cpu_tier in {"Apple M2", "Apple M3"} and ram_gb > 24:
            issues.append(
                ContradictionIssue(
                    code="H7_ARCHITECTURE_RAM_INVALID",
                    tier="hard",
                    field="ram_gb",
                    message=f"Chip '{cpu_tier}' bản tiêu chuẩn chỉ hỗ trợ tối đa 24 GB RAM.",
                )
            )

    if resolution in NON_LAPTOP_RESOLUTIONS:
        issues.append(
            ContradictionIssue(
                code="H8_NON_LAPTOP_RESOLUTION",
                tier="hard",
                field="resolution",
                message=f"Độ phân giải '{resolution}' không thuộc phân khúc laptop phổ thông.",
            )
        )

    # --- Tier 2: Soft contradictions (unusual / suspicious combinations) ---
    if is_like_new and is_repaired:
        issues.append(
            ContradictionIssue(
                code="S1_LIKE_NEW_AND_REPAIRED",
                tier="soft",
                field="is_repaired",
                message="Máy vừa đánh dấu 'Like New 99%' vừa đánh dấu 'Đã sửa chữa' — kết quả định giá có thể kém tin cậy.",
            )
        )

    if "rtx" in gpu_low and (
        (cpu_brand == "Intel" and re.match(r"^core\s*i[3579]$", cpu_low) and eff_gen <= 7)
        or (cpu_brand == "AMD" and "ai" not in cpu_low and eff_gen <= 2)
    ):
        issues.append(
            ContradictionIssue(
                code="S2_OLD_CPU_MODERN_RTX",
                tier="soft",
                field="gpu_chip",
                message=f"CPU đời cũ ('{cpu_tier}' Gen {eff_gen}) ít khi đi cùng card đồ họa '{gpu_chip}'.",
            )
        )

    if (
        gpu_chip == "Intel Iris Xe Graphics"
        and cpu_brand == "Intel"
        and re.match(r"^core\s*i[3579]$", cpu_low)
        and eff_gen < 11
    ) or (
        gpu_chip == "Intel Arc Graphics"
        and cpu_brand == "Intel"
        and bool(re.match(r"^core\s*i[3579]$", cpu_low))
    ):
        issues.append(
            ContradictionIssue(
                code="S3_IGPU_CPU_GEN_MISMATCH",
                tier="soft",
                field="gpu_chip",
                message=f"Card tích hợp '{gpu_chip}' thường không đi kèm '{cpu_tier}' Gen {eff_gen}.",
            )
        )

    is_flagship_rtx = gpu_chip in {"NVIDIA GeForce RTX 4080", "NVIDIA GeForce RTX 4090"}
    is_thin_form_factor = (
        (screen_size is not None and screen_size < 14.0)
        or series_category in _ULTRABOOK_OR_THIN_CATEGORIES
    )
    is_modern_ssd_era = (
        (cpu_brand == "Intel" and (eff_gen >= 13 or "ultra" in cpu_low))
        or (cpu_brand == "AMD" and eff_gen >= 7)
    )
    if (is_flagship_rtx and is_thin_form_factor) or (is_modern_ssd_era and hdd_gb > 0):
        issues.append(
            ContradictionIssue(
                code="S4_FORM_FACTOR_HDD_OR_TGP_MISMATCH",
                tier="soft",
                field="hdd_gb" if is_modern_ssd_era and hdd_gb > 0 else "gpu_chip",
                message=(
                    "Laptop đời mới hiếm khi còn sử dụng ổ cứng cơ HDD."
                    if is_modern_ssd_era and hdd_gb > 0
                    else f"Máy mỏng nhẹ hoặc màn hình nhỏ (<14\") hiếm khi trang bị '{gpu_chip}'."
                ),
            )
        )

    if (series == "MacBook Air" and ("pro" in cpu_low or "max" in cpu_low)) or (
        series == "MacBook Neo" and cpu_tier != "Apple A18 Pro"
    ):
        issues.append(
            ContradictionIssue(
                code="S5_SERIES_CHIP_TIER_MISMATCH",
                tier="soft",
                field="cpu_tier",
                message=f"Dòng '{series}' không có phiên bản cấu hình tiêu chuẩn dùng chip '{cpu_tier}'.",
            )
        )

    return issues


def is_gold_row_plausible(row: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate a Gold/Silver row dict for ETL plausibility and price-spec anomalies."""
    reasons: list[str] = []

    price = _to_optional_float(row.get("target_price"))
    if price is None or price < 500_000.0 or price > 200_000_000.0:
        reasons.append("E_PRICE_OUT_OF_RANGE")

    if _to_optional_int(row.get("is_severe_conflict")) == 1:
        reasons.append("E_SEVERE_NLP_CONFLICT")

    device_category = _to_enum_str(row.get("device_category"))
    if device_category in NON_LAPTOP_CATEGORIES:
        reasons.append("E_NON_LAPTOP_CATEGORY")

    brand = (_to_enum_str(row.get("canonical_brand")) or "unknown").strip()
    cpu_vendor = (_to_enum_str(row.get("cpu_vendor")) or "unknown").lower()
    cpu_family = (_to_enum_str(row.get("cpu_family")) or "unknown").lower()
    gpu_family = (_to_enum_str(row.get("gpu_family")) or "unknown").lower()
    gpu_tier = (_to_enum_str(row.get("gpu_tier")) or "unknown").lower()
    ram_gb = _to_optional_float(row.get("ram_gb_imputed", row.get("ram_gb")))
    ssd_gb = _to_optional_float(row.get("ssd_gb_imputed", row.get("ssd_gb")))

    if (
        brand not in {"Apple", "unknown"}
        and (cpu_family == "apple-m" or gpu_family == "apple_integrated")
    ) or (
        brand == "Apple" and (cpu_vendor == "amd" or gpu_family in {"rtx", "gtx"})
    ):
        reasons.append("E_BRAND_CPU_GPU_CONFLICT")

    if price is not None:
        if gpu_tier in HIGH_END_GPU_TIERS and price < PRICE_SPEC_FLOORS_VND["high_end_dgpu_or_m3_plus"]:
            reasons.append("E_PRICE_BELOW_SPEC_FLOOR")
        elif (
            (gpu_family == "rtx" or cpu_family in {"apple-m", "core-ultra"})
            and price < PRICE_SPEC_FLOORS_VND["rtx_or_apple_m_or_ultra"]
        ):
            reasons.append("E_PRICE_BELOW_SPEC_FLOOR")
        elif (
            ((ram_gb is not None and ram_gb >= 32.0) or (ssd_gb is not None and ssd_gb >= 1024.0))
            and price < PRICE_SPEC_FLOORS_VND["high_ram_or_1tb_ssd"]
        ):
            reasons.append("E_PRICE_BELOW_SPEC_FLOOR")

    return len(reasons) == 0, reasons
