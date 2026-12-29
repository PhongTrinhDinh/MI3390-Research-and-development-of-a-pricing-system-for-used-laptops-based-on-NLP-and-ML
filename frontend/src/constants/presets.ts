import type {
  ConditionToggleKey,
  OriginType,
  QuickPreset,
  RegionGroup,
  TaxonomyResponse,
  ValuationFormState,
} from "@/types/api";

export const NULL_SERIES_SENTINEL = "__NULL_SERIES__";

export const ORIGIN_OPTIONS: ReadonlyArray<{ label: string; value: OriginType }> = [
  { label: "Không rõ nguồn gốc", value: "unknown" },
  { label: "Chính hãng VN", value: "chinh_hang" },
  { label: "Xách tay", value: "xach_tay" },
];

export const REGION_OPTIONS: ReadonlyArray<{
  label: string;
  shortLabel: string;
  value: RegionGroup;
}> = [
  { label: "TP. Hồ Chí Minh", shortLabel: "TP. HCM", value: "hcm" },
  { label: "Hà Nội", shortLabel: "Hà Nội", value: "hanoi" },
  { label: "Đà Nẵng", shortLabel: "Đà Nẵng", value: "da_nang" },
  { label: "Đô thị loại 2 (Hải Phòng, Cần Thơ...)", shortLabel: "Đô thị loại 2", value: "tier_2" },
  { label: "Tỉnh / Thành khác", shortLabel: "Tỉnh khác", value: "other" },
];

export const CONDITION_TOGGLES: ReadonlyArray<{
  key: ConditionToggleKey;
  label: string;
  isNegative?: boolean;
}> = [
  { key: "has_warranty", label: "Còn bảo hành" },
  { key: "is_like_new", label: "Like New 99%" },
  { key: "has_bundle", label: "Kèm phụ kiện" },
  { key: "is_repaired", label: "Đã sửa chữa", isNegative: true },
  { key: "is_touch", label: "Màn cảm ứng" },
];

export const DEFAULT_FORM_STATE: ValuationFormState = {
  brand: "Lenovo",
  series: "ThinkPad",
  cpu_tier: "Core i5",
  cpu_gen: 12,
  gpu_chip: "Intel Iris Xe Graphics",
  ram_gb: 16,
  ssd_gb: 512,
  screen_size_inch: 14.0,
  resolution: "FHD",
  has_warranty: false,
  is_like_new: false,
  has_bundle: false,
  is_repaired: false,
  is_touch: false,
  origin_type: "unknown",
  region_group: "hcm",
  hdd_gb: 0,
  askingPriceInput: "",
};

export const QUICK_PRESETS: ReadonlyArray<QuickPreset> = [
  {
    id: "macbook-pro-m3-pro",
    label: "MacBook Pro M3 Pro",
    hint: "18GB · 512GB · 3K",
    values: {
      brand: "Apple",
      series: "MacBook Pro",
      cpu_tier: "Apple M3 Pro",
      cpu_gen: 3,
      gpu_chip: "Apple Silicon GPU",
      ram_gb: 18,
      ssd_gb: 512,
      screen_size_inch: 14.2,
      resolution: "3K",
      has_warranty: true,
      is_like_new: true,
      has_bundle: true,
      is_repaired: false,
      is_touch: false,
      origin_type: "chinh_hang",
      region_group: "hcm",
      hdd_gb: 0,
      asking_price_million: 36.5,
    },
  },
  {
    id: "asus-tuf-rtx-4060",
    label: "ASUS TUF RTX 4060",
    hint: "i7 Gen 13 · 16GB · 512GB",
    values: {
      brand: "ASUS",
      series: "TUF Gaming",
      cpu_tier: "Core i7",
      cpu_gen: 13,
      gpu_chip: "NVIDIA GeForce RTX 4060",
      ram_gb: 16,
      ssd_gb: 512,
      screen_size_inch: 15.6,
      resolution: "FHD",
      has_warranty: true,
      is_like_new: false,
      has_bundle: true,
      is_repaired: false,
      is_touch: false,
      origin_type: "chinh_hang",
      region_group: "hanoi",
      hdd_gb: 0,
      asking_price_million: 21.5,
    },
  },
  {
    id: "lenovo-thinkpad-i5",
    label: "Lenovo ThinkPad i5",
    hint: "Gen 12 · 16GB · 512GB",
    values: {
      brand: "Lenovo",
      series: "ThinkPad",
      cpu_tier: "Core i5",
      cpu_gen: 12,
      gpu_chip: "Intel Iris Xe Graphics",
      ram_gb: 16,
      ssd_gb: 512,
      screen_size_inch: 14.0,
      resolution: "FHD",
      has_warranty: false,
      is_like_new: true,
      has_bundle: false,
      is_repaired: false,
      is_touch: false,
      origin_type: "xach_tay",
      region_group: "hcm",
      hdd_gb: 0,
      asking_price_million: 12.8,
    },
  },
  {
    id: "acer-aspire-i3",
    label: "Acer Aspire i3",
    hint: "Gen 11 · 8GB · 256GB",
    values: {
      brand: "Acer",
      series: "Aspire",
      cpu_tier: "Core i3",
      cpu_gen: 11,
      gpu_chip: "Intel Graphics",
      ram_gb: 8,
      ssd_gb: 256,
      screen_size_inch: 15.6,
      resolution: "FHD",
      has_warranty: false,
      is_like_new: false,
      has_bundle: false,
      is_repaired: false,
      is_touch: false,
      origin_type: "chinh_hang",
      region_group: "tier_2",
      hdd_gb: 0,
      asking_price_million: 6.2,
    },
  },
];

// Minimal first-paint seed covering DEFAULT_FORM_STATE, QUICK_PRESETS, and vendor archetypes;
// replaced dynamically on boot by GET /api/v1/taxonomy.
export const FALLBACK_TAXONOMY: TaxonomyResponse = {
  "taxonomy_version": "1.1.0",
  "brands": ["Apple", "ASUS", "Lenovo", "Dell", "Acer", "Masstel"],
  "series_by_brand": {
    "Apple": ["MacBook Air", "MacBook Pro", "MacBook Neo"],
    "ASUS": ["TUF Gaming"],
    "Lenovo": ["ThinkPad"],
    "Dell": ["Inspiron"],
    "Acer": ["Aspire"],
    "Masstel": [],
  },
  "cpu_tiers": [
    { "name": "Core Ultra 7", "brand": "Intel", "locked_gen": 14, "default_gen": 14 },
    { "name": "Core i7", "brand": "Intel", "locked_gen": null, "default_gen": 12 },
    { "name": "Core i5", "brand": "Intel", "locked_gen": null, "default_gen": 12 },
    { "name": "Core i3", "brand": "Intel", "locked_gen": null, "default_gen": 12 },
    { "name": "Ryzen 5", "brand": "AMD", "locked_gen": null, "default_gen": 5 },
    { "name": "Apple M3 Pro", "brand": "Apple", "locked_gen": 3, "default_gen": 3 },
    { "name": "Apple M3", "brand": "Apple", "locked_gen": 3, "default_gen": 3 },
    { "name": "Apple A18 Pro", "brand": "Apple", "locked_gen": 1, "default_gen": 1 },
    { "name": "Snapdragon X Elite", "brand": "Qualcomm", "locked_gen": 1, "default_gen": 1 },
  ],
  "dedicated_gpus": ["NVIDIA GeForce RTX 4060"],
  "integrated_gpus": [
    "Intel Arc Graphics",
    "Intel Iris Xe Graphics",
    "Intel Graphics",
    "AMD Radeon Graphics",
    "Apple Silicon GPU",
    "Qualcomm Adreno",
  ],
  "ram_options_gb": [8, 16, 18, 32],
  "ssd_options_gb": [256, 512, 1024],
  "hdd_options_gb": [0, 250, 320, 500, 1000, 1024, 2048],
  "resolutions": [
    { "name": "FHD", "pixels": "1920x1080" },
    { "name": "3K", "pixels": "3072x1920" },
  ],
};
