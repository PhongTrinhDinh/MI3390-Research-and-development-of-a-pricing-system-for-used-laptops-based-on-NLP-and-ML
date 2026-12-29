export type TouchSensitive = "touch" | "no_touch" | "unknown";
export type OriginType = "chinh_hang" | "xach_tay" | "unknown";
export type RegionGroup = "hcm" | "hanoi" | "da_nang" | "tier_2" | "other";
export type HddCapacityGb = 0 | 250 | 320 | 500 | 1000 | 1024 | 2048;

// GET /health (returned on both HTTP 200 and HTTP 503)
export interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
}

// GET /api/v1/taxonomy
export interface CpuTierOption {
  name: string;
  brand: string; // "Intel" | "AMD" | "Apple" | "Qualcomm"
  locked_gen: number | null; // non-null => lock cpu_gen input in UI
  default_gen: number;
}

export interface ResolutionOption {
  name: string; // send this value in PredictionRequest.resolution
  pixels: string; // display label helper, e.g. "1920x1080"
}

export interface TaxonomyResponse {
  taxonomy_version: string;
  brands: string[];
  series_by_brand: Record<string, string[]>; // non-laptop categories excluded; may be []
  cpu_tiers: CpuTierOption[];
  dedicated_gpus: string[];
  integrated_gpus: string[];
  ram_options_gb: number[];
  ssd_options_gb: number[];
  hdd_options_gb: HddCapacityGb[];
  resolutions: ResolutionOption[];
}

// POST /api/v1/predictions (strict: backend sets extra="forbid")
export interface PredictionRequest {
  brand: string;
  series?: string | null; // null when unknown or brand has no series
  cpu_tier: string;
  gpu_chip: string;
  ram_gb: number;
  ssd_gb: number;
  resolution: string;

  hdd_gb?: HddCapacityGb; // default: 0
  cpu_gen?: number | null; // integer 1..16 or null (default: null -> tier default)
  screen_size_inch?: number; // 10.0..18.5 (default: 15.6)
  touch_sensitive?: TouchSensitive; // default: "no_touch"
  origin_type?: OriginType; // default: "unknown"
  region_group?: RegionGroup; // default: "hcm"
  has_warranty?: boolean; // default: false
  has_bundle?: boolean; // default: false
  is_like_new?: boolean; // default: false
  is_repaired?: boolean; // default: false
  seller_sold_count?: number; // integer >= 0 (default: 0)
}

// POST /api/v1/predictions -> 200
export interface PredictionResponse {
  predicted_price_vnd: number; // integer VND, rounded up to nearest 1,000
  fair_price_min_vnd: number; // integer VND, rounded up to nearest 1,000
  fair_price_max_vnd: number; // integer VND, rounded up to nearest 1,000
}

// GET /api/v1/metadata -> 200 (optional diagnostics endpoint)
export interface MetadataResponse {
  taxonomy_version: string;
  schema_info: Record<string, unknown>;
  params: Record<string, unknown>;
  best_iteration: number | null;
  test_metrics: Record<string, number>;
}

// Error payloads (HTTP 422 / 503)
export interface ValidationErrorItem {
  loc: Array<string | number>;
  msg: string;
  type: string;
}

export interface ApiErrorResponse {
  detail: string | ValidationErrorItem[];
}

// ---------------------------------------------------------------------------
// Frontend-only UI state & presentation contracts (never sent to backend)
// ---------------------------------------------------------------------------

export type ServiceHealthState = "checking" | "ready" | "degraded" | "offline";

export interface ValuationFormState {
  brand: string;
  series: string | null;
  cpu_tier: string;
  cpu_gen: number;
  gpu_chip: string;
  ram_gb: number;
  ssd_gb: number;
  screen_size_inch: number;
  resolution: string;
  has_warranty: boolean;
  is_like_new: boolean;
  has_bundle: boolean;
  is_repaired: boolean;
  is_touch: boolean;
  origin_type: OriginType;
  region_group: RegionGroup;
  hdd_gb: HddCapacityGb;
  askingPriceInput: string;
}

export type ConditionToggleKey =
  | "has_warranty"
  | "is_like_new"
  | "has_bundle"
  | "is_repaired"
  | "is_touch";

export interface QuickPreset {
  id: string;
  label: string;
  hint: string;
  values: Omit<ValuationFormState, "askingPriceInput"> & {
    asking_price_million: number;
  };
}

export type DealVerdictTone = "good" | "fair" | "high";

export interface DealAssessment {
  askVnd: number;
  diffPct: number;
  diffPctFormatted: string;
  verdict: "Giá hời" | "Giá hợp lý" | "Giá cao";
  tone: DealVerdictTone;
  advice: string;
}

export interface NormalizedApiError {
  kind: "network" | "unavailable" | "validation" | "server";
  status: number | null;
  message: string;
}

export interface SubmittedValuationSnapshot {
  response: PredictionResponse;
  previousPredictedVnd: number | null;
  primaryChips: string[];
  conditionChips: string[];
  askingPriceMillion: number | null;
  fingerprint: string;
}
