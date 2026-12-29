import pytest
from src.validation.input_consistency import evaluate_online_input, is_gold_row_plausible

BASE_VALID = {
    "brand": "Lenovo",
    "series": "ThinkPad",
    "cpu_tier": "Core i5",
    "cpu_gen": 12,
    "gpu_chip": "Intel Iris Xe Graphics",
    "ram_gb": 16,
    "ssd_gb": 512,
    "hdd_gb": 0,
    "screen_size_inch": 14.0,
    "resolution": "FHD",
    "touch_sensitive": "no_touch",
    "has_warranty": False,
    "has_bundle": False,
    "is_like_new": False,
    "is_repaired": False,
}


@pytest.mark.parametrize(
    "overrides,expected_code",
    [
        (
            {
                "brand": "Apple",
                "series": "ThinkPad",
                "cpu_tier": "Apple M3",
                "cpu_gen": 3,
                "gpu_chip": "Apple Silicon GPU",
            },
            "H1_BRAND_SERIES_MISMATCH",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Core Ultra 7",
                "cpu_gen": 14,
                "gpu_chip": "Intel Arc Graphics",
            },
            "H2_APPLE_CPU_INCOMPATIBLE",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Ryzen 7",
                "cpu_gen": 7,
                "gpu_chip": "AMD Radeon 780M",
            },
            "H2_APPLE_CPU_INCOMPATIBLE",
        ),
        (
            {
                "brand": "Dell",
                "series": "Inspiron",
                "cpu_tier": "Apple M3",
                "cpu_gen": 3,
                "gpu_chip": "Apple Silicon GPU",
            },
            "H2_APPLE_CPU_INCOMPATIBLE",
        ),
        ({"cpu_tier": "Core i7", "gpu_chip": "AMD Radeon 780M"}, "H3_CPU_GPU_VENDOR_CONFLICT"),
        (
            {"cpu_tier": "Ryzen 7", "cpu_gen": 7, "gpu_chip": "Intel Iris Xe Graphics"},
            "H3_CPU_GPU_VENDOR_CONFLICT",
        ),
        (
            {
                "brand": "ASUS",
                "series": None,
                "cpu_tier": "Snapdragon X Elite",
                "cpu_gen": 1,
                "gpu_chip": "NVIDIA GeForce RTX 4060",
            },
            "H3_CPU_GPU_VENDOR_CONFLICT",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Apple M3",
                "cpu_gen": 3,
                "gpu_chip": "Intel Iris Xe Graphics",
            },
            "H3_CPU_GPU_VENDOR_CONFLICT",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Core i7",
                "cpu_gen": 10,
                "gpu_chip": "NVIDIA GeForce RTX 4060",
            },
            "H3_CPU_GPU_VENDOR_CONFLICT",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Apple M3",
                "cpu_gen": 12,
                "gpu_chip": "Apple Silicon GPU",
            },
            "H4_LOCKED_CPU_GEN_MISMATCH",
        ),
        (
            {
                "brand": "ASUS",
                "series": "Zenbook",
                "cpu_tier": "Core Ultra 7",
                "cpu_gen": 12,
                "gpu_chip": "Intel Arc Graphics",
            },
            "H4_LOCKED_CPU_GEN_MISMATCH",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Core i7",
                "cpu_gen": 12,
                "gpu_chip": "Intel Graphics",
            },
            "H4_INTEL_MAC_MAX_GEN_EXCEEDED",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Air",
                "cpu_tier": "Apple M3",
                "cpu_gen": 3,
                "gpu_chip": "Apple Silicon GPU",
                "touch_sensitive": "touch",
            },
            "H5_APPLE_TOUCHSCREEN_UNSUPPORTED",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Apple M3",
                "cpu_gen": 3,
                "gpu_chip": "Apple Silicon GPU",
                "hdd_gb": 500,
            },
            "H6_SOC_SPINNING_HDD_UNSUPPORTED",
        ),
        (
            {
                "brand": "Microsoft",
                "series": "Surface Pro",
                "cpu_tier": "Snapdragon X Elite",
                "cpu_gen": 1,
                "gpu_chip": "Qualcomm Adreno",
                "hdd_gb": 1000,
            },
            "H6_SOC_SPINNING_HDD_UNSUPPORTED",
        ),
        ({"ram_gb": 18}, "H7_ARCHITECTURE_RAM_INVALID"),
        ({"ram_gb": 36}, "H7_ARCHITECTURE_RAM_INVALID"),
        (
            {
                "brand": "Apple",
                "series": "MacBook Air",
                "cpu_tier": "Apple M1",
                "cpu_gen": 1,
                "gpu_chip": "Apple Silicon GPU",
                "ram_gb": 32,
            },
            "H7_ARCHITECTURE_RAM_INVALID",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Pro",
                "cpu_tier": "Apple M2",
                "cpu_gen": 2,
                "gpu_chip": "Apple Silicon GPU",
                "ram_gb": 32,
            },
            "H7_ARCHITECTURE_RAM_INVALID",
        ),
        ({"resolution": "5K"}, "H8_NON_LAPTOP_RESOLUTION"),
    ],
)
def test_hard_contradictions_detected(overrides, expected_code):
    issues = evaluate_online_input({**BASE_VALID, **overrides})
    hard_codes = [i.code for i in issues if i.tier == "hard"]
    assert expected_code in hard_codes


def test_legacy_intel_mac_with_hdd_is_not_hard_blocked():
    issues = evaluate_online_input(
        {
            **BASE_VALID,
            "brand": "Apple",
            "series": "MacBook Pro",
            "cpu_tier": "Core i5",
            "cpu_gen": 3,
            "gpu_chip": "Intel Graphics",
            "hdd_gb": 500,
        }
    )
    assert [i for i in issues if i.tier == "hard"] == []


@pytest.mark.parametrize(
    "overrides,expected_soft_code",
    [
        ({"is_like_new": True, "is_repaired": True}, "S1_LIKE_NEW_AND_REPAIRED"),
        (
            {
                "brand": "ASUS",
                "series": "TUF Gaming",
                "cpu_tier": "Core i5",
                "cpu_gen": 6,
                "gpu_chip": "NVIDIA GeForce RTX 4060",
            },
            "S2_OLD_CPU_MODERN_RTX",
        ),
        (
            {"cpu_tier": "Core i5", "cpu_gen": 8, "gpu_chip": "Intel Iris Xe Graphics"},
            "S3_IGPU_CPU_GEN_MISMATCH",
        ),
        (
            {"cpu_tier": "Core i7", "cpu_gen": 12, "gpu_chip": "Intel Arc Graphics"},
            "S3_IGPU_CPU_GEN_MISMATCH",
        ),
        (
            {
                "series": "ThinkPad",
                "screen_size_inch": 13.3,
                "gpu_chip": "NVIDIA GeForce RTX 4090",
            },
            "S4_FORM_FACTOR_HDD_OR_TGP_MISMATCH",
        ),
        (
            {"cpu_tier": "Core i5", "cpu_gen": 13, "hdd_gb": 1000},
            "S4_FORM_FACTOR_HDD_OR_TGP_MISMATCH",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Air",
                "cpu_tier": "Apple M3 Max",
                "cpu_gen": 3,
                "gpu_chip": "Apple Silicon GPU",
            },
            "S5_SERIES_CHIP_TIER_MISMATCH",
        ),
        (
            {
                "brand": "Apple",
                "series": "MacBook Neo",
                "cpu_tier": "Apple M3",
                "cpu_gen": 3,
                "gpu_chip": "Apple Silicon GPU",
            },
            "S5_SERIES_CHIP_TIER_MISMATCH",
        ),
    ],
)
def test_soft_contradictions_detected_without_hard_block(overrides, expected_soft_code):
    issues = evaluate_online_input({**BASE_VALID, **overrides})
    assert [i for i in issues if i.tier == "hard"] == []
    assert expected_soft_code in [i.code for i in issues if i.tier == "soft"]


def test_gold_row_plausibility_rejects_empirical_poisoned_cases():
    ok_dell_m2, reasons1 = is_gold_row_plausible(
        {
            "target_price": 10_990_000.0,
            "canonical_brand": "HP",
            "device_category": "Enterprise Business",
            "cpu_vendor": "apple",
            "cpu_family": "apple-m",
            "gpu_family": "apple_integrated",
            "gpu_tier": "unknown",
            "ram_gb_imputed": 16.0,
            "ssd_gb_imputed": 256.0,
            "is_severe_conflict": 0,
        }
    )
    assert not ok_dell_m2 and "E_BRAND_CPU_GPU_CONFLICT" in reasons1

    ok_bait_rtx, reasons2 = is_gold_row_plausible(
        {
            "target_price": 1_600_000.0,
            "canonical_brand": "Lenovo",
            "device_category": "Gaming",
            "cpu_vendor": "amd",
            "cpu_family": "ryzen-7",
            "gpu_family": "rtx",
            "gpu_tier": "3060",
            "ram_gb_imputed": 16.0,
            "ssd_gb_imputed": 512.0,
            "is_severe_conflict": 0,
        }
    )
    assert not ok_bait_rtx and "E_PRICE_BELOW_SPEC_FLOOR" in reasons2

    ok_desktop, reasons3 = is_gold_row_plausible(
        {
            "target_price": 35_000_000.0,
            "canonical_brand": "Apple",
            "device_category": "Workstation PC",
            "cpu_vendor": "apple",
            "cpu_family": "apple-m",
            "gpu_family": "apple_integrated",
            "gpu_tier": "unknown",
            "ram_gb_imputed": 32.0,
            "ssd_gb_imputed": 512.0,
            "is_severe_conflict": 0,
        }
    )
    assert not ok_desktop and "E_NON_LAPTOP_CATEGORY" in reasons3

    ok_clean, reasons_clean = is_gold_row_plausible(
        {
            "target_price": 14_500_000.0,
            "canonical_brand": "Lenovo",
            "device_category": "Enterprise Business",
            "cpu_vendor": "intel",
            "cpu_family": "core-i5",
            "gpu_family": "iris_xe",
            "gpu_tier": "unknown",
            "ram_gb_imputed": 16.0,
            "ssd_gb_imputed": 512.0,
            "is_severe_conflict": 0,
        }
    )
    assert ok_clean and reasons_clean == []
