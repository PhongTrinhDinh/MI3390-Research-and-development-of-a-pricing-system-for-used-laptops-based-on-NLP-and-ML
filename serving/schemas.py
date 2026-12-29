from __future__ import annotations

import json
import os
import re
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.validation.input_consistency import (
    NON_LAPTOP_CATEGORIES,
    NON_LAPTOP_RESOLUTIONS,
    ContradictionIssue,
    evaluate_online_input,
    resolve_cpu_gen_rule,
)

_DEFAULT_DICT_PATH = Path(__file__).resolve().parent.parent / "docs" / "taxonomy_dictionary.json"


def _load_taxonomy() -> dict[str, Any]:
    path = Path(os.getenv("TAXONOMY_DICT_PATH", str(_DEFAULT_DICT_PATH)))
    return json.loads(path.read_text(encoding="utf-8"))


_TAXONOMY = _load_taxonomy()
TAXONOMY_VERSION: str = _TAXONOMY.get("version", "unknown")


def _make_str_enum(name: str, values: list[str]) -> type[StrEnum]:
    return StrEnum(name, {v: v for v in values})


def _make_int_enum(name: str, values: list[int]) -> type[IntEnum]:
    return IntEnum(name, {f"V_{v}": v for v in values})


_NON_LAPTOP_CATEGORIES = NON_LAPTOP_CATEGORIES
_LAPTOP_SERIES = [
    s for s in _TAXONOMY["series"] if s.get("category") not in _NON_LAPTOP_CATEGORIES
]
_LAPTOP_RESOLUTIONS = [
    r for r in _TAXONOMY["resolution"]["standards"] if r["canonical_name"] not in NON_LAPTOP_RESOLUTIONS
]

BrandEnum = _make_str_enum("BrandEnum", [b["canonical_name"] for b in _TAXONOMY["brands"]])
SeriesEnum = _make_str_enum("SeriesEnum", [s["canonical_name"] for s in _LAPTOP_SERIES])
CpuTierEnum = _make_str_enum("CpuTierEnum", [t["canonical_name"] for t in _TAXONOMY["cpu"]["tiers"]])
ResolutionEnum = _make_str_enum("ResolutionEnum", [r["canonical_name"] for r in _LAPTOP_RESOLUTIONS])

_DEDICATED_GPUS = [g["canonical_name"] for g in _TAXONOMY["gpu"]["dedicated_chips"]]
_INTEGRATED_GPUS = [g["canonical_name"] for g in _TAXONOMY["gpu"]["integrated_chips"]]
GpuChipEnum = _make_str_enum("GpuChipEnum", _DEDICATED_GPUS + _INTEGRATED_GPUS)

RamCapacityEnum = _make_int_enum("RamCapacityEnum", _TAXONOMY["ram"]["standard_capacities_gb"])
StorageCapacityEnum = _make_int_enum("StorageCapacityEnum", _TAXONOMY["storage"]["standard_capacities_gb"])

_SERIES_META: dict[str, dict[str, str]] = {
    s["canonical_name"]: {"brand": s["brand"], "category": s["category"]}
    for s in _LAPTOP_SERIES
}
_CPU_TIER_BRAND: dict[str, str] = {
    t["canonical_name"]: t["brand"] for t in _TAXONOMY["cpu"]["tiers"]
}
_DEDICATED_GPU_SET = frozenset(_DEDICATED_GPUS)
_KNOWN_GPU_TIERS = frozenset({
    "1050", "1650", "1660", "2060", "2070",
    "3050", "3060", "3070", "3080",
    "4050", "4060", "4070", "4080",
    "520", "530", "620", "630",
})


def _map_cpu_specs(cpu_tier: str, cpu_gen: int | None, vendor_hint: str | None) -> tuple[str, str, float]:
    low = cpu_tier.lower()
    vendor = (vendor_hint or "unknown").lower()
    if "ultra" in low:
        vendor, family, default_gen = "intel", "core-ultra", 14
    elif re.match(r"^core\s*i([3579])$", low):
        vendor, family, default_gen = "intel", f"core-i{low[-1]}", 12
    elif "ryzen" in low:
        m_ryzen = re.search(r"([3579])", low)
        vendor = "amd"
        family = f"ryzen-{m_ryzen.group(1)}" if m_ryzen else "unknown"
        default_gen = 7 if "ai" in low else 5
    elif re.match(r"^apple\s*m([1-9])", low):
        vendor, family = "apple", "apple-m"
        default_gen = int(re.search(r"m([1-9])", low).group(1))
    else:
        family = "unknown"
        default_gen = 14 if re.match(r"^core\s*[357]$", low) else 1
    return vendor, family, float(cpu_gen if cpu_gen is not None else default_gen)


def _map_gpu_specs(gpu_chip: str) -> tuple[str, str, str]:
    low = gpu_chip.lower()
    gpu_type = "discrete" if gpu_chip in _DEDICATED_GPU_SET else "integrated"
    if "rtx a" in low or "quadro" in low:
        family = "quadro_workstation"
    elif "rtx" in low:
        family = "rtx"
    elif "gtx" in low:
        family = "gtx"
    elif re.search(r"\bmx\s*\d+", low):
        family = "mx"
    elif "iris xe" in low:
        family = "iris_xe"
    elif "uhd" in low or "intel graphics" in low:
        family = "intel_uhd"
    elif "intel hd" in low:
        family = "intel_hd"
    elif "radeon" in low:
        family = "radeon"
    elif "apple" in low:
        family = "apple_integrated"
    else:
        family = "unknown"

    m = re.search(r"(\d{3,4})", gpu_chip)
    tier = m.group(1) if (m and m.group(1) in _KNOWN_GPU_TIERS) else ("other" if m else "unknown")
    return gpu_type, family, tier


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brand: BrandEnum
    series: SeriesEnum | None = None
    cpu_tier: CpuTierEnum
    gpu_chip: GpuChipEnum
    ram_gb: RamCapacityEnum
    ssd_gb: StorageCapacityEnum
    resolution: ResolutionEnum

    hdd_gb: Literal[0, 250, 320, 500, 1000, 1024, 2048] = 0
    cpu_gen: int | None = Field(default=None, ge=1, le=16)
    screen_size_inch: float = Field(default=15.6, ge=10.0, le=18.5)
    touch_sensitive: Literal["touch", "no_touch", "unknown"] = "no_touch"
    origin_type: Literal["chinh_hang", "xach_tay", "unknown"] = "unknown"
    region_group: Literal["hcm", "hanoi", "da_nang", "tier_2", "other"] = "hcm"
    has_warranty: bool = False
    has_bundle: bool = False
    is_like_new: bool = False
    is_repaired: bool = False
    seller_sold_count: int = Field(default=0, ge=0)

    def _to_consistency_dict(self) -> dict[str, Any]:
        return {
            "brand": self.brand.value,
            "series": self.series.value if self.series is not None else None,
            "cpu_tier": self.cpu_tier.value,
            "cpu_gen": self.cpu_gen,
            "gpu_chip": self.gpu_chip.value,
            "ram_gb": int(self.ram_gb),
            "ssd_gb": int(self.ssd_gb),
            "hdd_gb": int(self.hdd_gb),
            "screen_size_inch": float(self.screen_size_inch),
            "resolution": self.resolution.value,
            "touch_sensitive": self.touch_sensitive,
            "has_warranty": bool(self.has_warranty),
            "has_bundle": bool(self.has_bundle),
            "is_like_new": bool(self.is_like_new),
            "is_repaired": bool(self.is_repaired),
        }

    def get_soft_warnings(self) -> list[ContradictionIssue]:
        """Return non-blocking semantic/era contradiction warnings for this request."""
        return [i for i in evaluate_online_input(self._to_consistency_dict()) if i.tier == "soft"]

    @model_validator(mode="after")
    def _validate_hardware_compatibility(self) -> "PredictionRequest":
        hard_errors = [i for i in evaluate_online_input(self._to_consistency_dict()) if i.tier == "hard"]
        if hard_errors:
            first = hard_errors[0]
            raise ValueError(f"[{first.code}] {first.message}")
        return self

    def to_gold_features(self) -> dict[str, Any]:
        """Convert structured taxonomy input into the 23 Gold-level features expected by LaptopPricePredictor."""
        cpu_vendor, cpu_family, cpu_gen_val = _map_cpu_specs(
            self.cpu_tier.value,
            self.cpu_gen,
            vendor_hint=_CPU_TIER_BRAND.get(self.cpu_tier.value),
        )
        if (
            self.brand.value == "Apple"
            and self.cpu_gen is None
            and cpu_vendor == "intel"
            and re.match(r"^core\s*i[3579]$", self.cpu_tier.value.lower())
        ):
            cpu_gen_val = 10.0
        gpu_type, gpu_family, gpu_tier = _map_gpu_specs(self.gpu_chip.value)
        series_val = self.series.value if self.series is not None else "unknown"
        device_category = _SERIES_META[series_val]["category"] if self.series is not None else "unknown"

        return {
            "has_warranty": float(self.has_warranty),
            "has_bundle": float(self.has_bundle),
            "is_like_new": float(self.is_like_new),
            "is_repaired": float(self.is_repaired),
            "is_gpu_inferred": 0.0,
            "ram_gb_imputed": float(int(self.ram_gb)),
            "ssd_gb_imputed": float(int(self.ssd_gb)),
            "hdd_gb_imputed": float(self.hdd_gb),
            "cpu_gen_imputed": cpu_gen_val,
            "screen_size_inch_imputed": float(self.screen_size_inch),
            "seller_sold_count_imputed": float(self.seller_sold_count),
            "canonical_brand": self.brand.value,
            "canonical_series": series_val,
            "device_category": device_category,
            "cpu_vendor": cpu_vendor,
            "cpu_family": cpu_family,
            "gpu_type": gpu_type,
            "gpu_tier": gpu_tier,
            "gpu_family": gpu_family,
            "canonical_resolution": self.resolution.value,
            "touch_sensitive": self.touch_sensitive,
            "origin_type": self.origin_type,
            "region_group": self.region_group,
        }


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool


class PredictionResponse(BaseModel):
    predicted_price_vnd: int
    fair_price_min_vnd: int
    fair_price_max_vnd: int


class MetadataResponse(BaseModel):
    taxonomy_version: str
    schema_info: dict[str, Any]
    params: dict[str, Any]
    best_iteration: int | None = None
    test_metrics: dict[str, Any] = Field(default_factory=dict)


class PredictionFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: str = Field(..., min_length=4, max_length=64)
    actual_price_vnd: int = Field(..., ge=500_000, le=200_000_000)
    notes: str | None = Field(default=None, max_length=256)


class PredictionFeedbackResponse(BaseModel):
    prediction_id: str
    predicted_price_vnd: int
    actual_price_vnd: int
    abs_error_vnd: int
    ape: float
    within_fair_range: bool
    rolling_metrics: dict[str, Any] = Field(default_factory=dict)


class MonitoringSummaryResponse(BaseModel):
    status: Literal["healthy", "warning", "critical", "degraded", "insufficient_data"]
    operational: dict[str, Any] = Field(default_factory=dict)
    drift: dict[str, Any] = Field(default_factory=dict)
    accuracy: dict[str, Any] = Field(default_factory=dict)
    recent_alerts: list[dict[str, Any]] = Field(default_factory=list)


class ContradictionIssueItem(BaseModel):
    code: str
    tier: Literal["hard", "soft"]
    field: str
    message: str


class ValidationDiagnosticsResponse(BaseModel):
    valid: bool
    hard_errors: list[ContradictionIssueItem] = Field(default_factory=list)
    soft_warnings: list[ContradictionIssueItem] = Field(default_factory=list)


class CpuTierOption(BaseModel):
    name: str
    brand: str
    locked_gen: int | None = None
    default_gen: int


class ResolutionOption(BaseModel):
    name: str
    pixels: str


class TaxonomyResponse(BaseModel):
    taxonomy_version: str
    brands: list[str]
    series_by_brand: dict[str, list[str]]
    cpu_tiers: list[CpuTierOption]
    dedicated_gpus: list[str]
    integrated_gpus: list[str]
    ram_options_gb: list[int]
    ssd_options_gb: list[int]
    hdd_options_gb: list[int]
    resolutions: list[ResolutionOption]


def _resolve_cpu_gen_rule(name: str, brand: str) -> tuple[int | None, int]:
    return resolve_cpu_gen_rule(name, brand)


def get_ui_taxonomy() -> TaxonomyResponse:
    brands = [b["canonical_name"] for b in _TAXONOMY["brands"]]
    series_by_brand = {
        b: [s["canonical_name"] for s in _LAPTOP_SERIES if s["brand"] == b]
        for b in brands
    }
    cpu_tiers = [
        CpuTierOption(
            name=t["canonical_name"],
            brand=t["brand"],
            locked_gen=locked,
            default_gen=default,
        )
        for t in _TAXONOMY["cpu"]["tiers"]
        for locked, default in [_resolve_cpu_gen_rule(t["canonical_name"], t["brand"])]
    ]
    return TaxonomyResponse(
        taxonomy_version=TAXONOMY_VERSION,
        brands=brands,
        series_by_brand=series_by_brand,
        cpu_tiers=cpu_tiers,
        dedicated_gpus=list(_DEDICATED_GPUS),
        integrated_gpus=list(_INTEGRATED_GPUS),
        ram_options_gb=list(_TAXONOMY["ram"]["standard_capacities_gb"]),
        ssd_options_gb=list(_TAXONOMY["storage"]["standard_capacities_gb"]),
        hdd_options_gb=[0, 250, 320, 500, 1000, 1024, 2048],
        resolutions=[
            ResolutionOption(name=r["canonical_name"], pixels=r["pixels"])
            for r in _LAPTOP_RESOLUTIONS
        ],
    )
