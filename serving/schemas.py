from __future__ import annotations

import json
import os
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ml.feature_mapping import map_cpu_specs, map_gpu_specs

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


BrandEnum = _make_str_enum("BrandEnum", [b["canonical_name"] for b in _TAXONOMY["brands"]])
SeriesEnum = _make_str_enum("SeriesEnum", [s["canonical_name"] for s in _TAXONOMY["series"]])
CpuTierEnum = _make_str_enum("CpuTierEnum", [t["canonical_name"] for t in _TAXONOMY["cpu"]["tiers"]])
ResolutionEnum = _make_str_enum("ResolutionEnum", [r["canonical_name"] for r in _TAXONOMY["resolution"]["standards"]])

_DEDICATED_GPUS = [g["canonical_name"] for g in _TAXONOMY["gpu"]["dedicated_chips"]]
_INTEGRATED_GPUS = [g["canonical_name"] for g in _TAXONOMY["gpu"]["integrated_chips"]]
GpuChipEnum = _make_str_enum("GpuChipEnum", _DEDICATED_GPUS + _INTEGRATED_GPUS)

RamCapacityEnum = _make_int_enum("RamCapacityEnum", _TAXONOMY["ram"]["standard_capacities_gb"])
StorageCapacityEnum = _make_int_enum("StorageCapacityEnum", _TAXONOMY["storage"]["standard_capacities_gb"])

_SERIES_META: dict[str, dict[str, str]] = {
    s["canonical_name"]: {"brand": s["brand"], "category": s["category"]}
    for s in _TAXONOMY["series"]
}
_CPU_TIER_BRAND: dict[str, str] = {
    t["canonical_name"]: t["brand"] for t in _TAXONOMY["cpu"]["tiers"]
}
_DEDICATED_GPU_SET = frozenset(_DEDICATED_GPUS)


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

    @model_validator(mode="after")
    def _validate_brand_series(self) -> "PredictionRequest":
        if self.series is not None:
            expected_brand = _SERIES_META[self.series.value]["brand"]
            if self.brand.value != expected_brand:
                raise ValueError(
                    f"Series '{self.series.value}' belongs to brand '{expected_brand}', not '{self.brand.value}'."
                )
        return self

    def to_gold_features(self) -> dict[str, Any]:
        """Convert structured taxonomy input into the 23 Gold-level features expected by LaptopPricePredictor."""
        cpu_vendor, cpu_family, cpu_gen_val = map_cpu_specs(
            self.cpu_tier.value,
            self.cpu_gen,
            vendor_hint=_CPU_TIER_BRAND.get(self.cpu_tier.value),
        )
        gpu_type, gpu_family, gpu_tier = map_gpu_specs(self.gpu_chip.value, _DEDICATED_GPU_SET)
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
    predicted_price_vnd: float
    fair_price_min_vnd: float
    fair_price_max_vnd: float


class MetadataResponse(BaseModel):
    taxonomy_version: str
    schema_info: dict[str, Any]
    params: dict[str, Any]
    best_iteration: int | None = None
    test_metrics: dict[str, Any] = Field(default_factory=dict)
