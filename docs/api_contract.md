# Frontend–Backend Contract (Vue.js SPA ↔ FastAPI Serving)

Source of truth for the boundary between the Vue.js frontend and the FastAPI backend (`serving/app.py`, `serving/schemas.py`).

---

## 1. Transport & Hosting Boundary

- **Content-Type:** `application/json; charset=utf-8` on all API requests and responses.
- **Production / Docker (same-origin):** FastAPI serves the built Vue SPA (`dist/`) at `/` and exposes API routes under `/health` and `/api/v1/*` on the same port (`8000`). No CORS headers are needed.
- **Local Development:** Vite dev server proxies `/api` and `/health` to `http://127.0.0.1:8000` so frontend code always uses relative paths (`fetch('/api/v1/predictions', ...)`), never hardcoded hosts.
- **Versioning:** Breaking schema changes require a new path prefix (`/api/v2/...`). Additive optional fields are backward-compatible.

---

## 2. TypeScript Type Contracts

Copy these types directly into the Vue app (e.g. `src/types/api.ts`):

```typescript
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
  fair_price_min_vnd: number;  // integer VND, rounded up to nearest 1,000
  fair_price_max_vnd: number;  // integer VND, rounded up to nearest 1,000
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
```

---

## 3. Endpoint Specifications

### 3.1 `GET /health`
Used on app boot to check whether predictions are enabled.
- **`200 OK`**: `{"status": "ok", "model_loaded": true}` — enable submit button, hide degraded banner.
- **`503 Service Unavailable`**: `{"status": "degraded", "model_loaded": false}` — disable submit button, show degraded banner. *(Note: still returns a valid `HealthResponse` JSON body.)*

### 3.2 `GET /api/v1/taxonomy`
Populates all hardware dropdowns and cascading rules. Works even when `/health` is `503`.
- **`200 OK`**: `TaxonomyResponse`.

### 3.3 `POST /api/v1/predictions`
Runs CatBoost valuation on structured specs. Safe to retry (read-only inference, no state mutation).
- **Request:** `PredictionRequest`. **Must not** include frontend-only fields such as `asking_price_million` (`ConfigDict(extra="forbid")` rejects unknown keys with `422`).
- **`200 OK`**: `PredictionResponse`. Guaranteed invariant: `0 < fair_price_min_vnd <= predicted_price_vnd <= fair_price_max_vnd`, all multiples of `1000`.
- **`422 Unprocessable Entity`**: `ApiErrorResponse` (`detail` is `ValidationErrorItem[]`) when enum values, numeric bounds, extra keys, or hardware compatibility rules fail.
- **`503 Service Unavailable`**: `{"detail": "Pricing model is not loaded."}`.

### 3.4 `GET /api/v1/metadata`
Optional diagnostics endpoint (not required by main valuation UI).
- **`200 OK`**: `MetadataResponse`.
- **`503 Service Unavailable`**: `{"detail": "Pricing model is not loaded."}`.

---

## 4. Hardware Compatibility & Cascading Contract

The backend enforces strict hardware rules in `PredictionRequest._validate_hardware_compatibility`. The Vue UI **must** filter choices proactively so normal dropdown selections never trigger a `422`:

| Rule | Backend Enforcement (`422` if violated) | Required Vue Cascading Behavior |
| :--- | :--- | :--- |
| **Brand ↔ Series** | If `series !== null`, `series` must belong to `series_by_brand[brand]`. | Filter Series dropdown to `series_by_brand[brand]` plus an `"Unknown / Other"` option mapped to `null`. If `series_by_brand[brand]` is empty (e.g. `Masstel`), auto-select `null`. |
| **Apple ↔ CPU** | `brand === "Apple"` rejects `"AMD"` and `"Qualcomm"` CPUs. Non-Apple brands reject `"Apple"` CPUs. | When `brand === "Apple"`, show only `Apple` CPUs + `Intel` `"Core i*"` CPUs. When `brand !== "Apple"`, hide all `Apple` CPUs. |
| **Apple ↔ GPU** | `brand === "Apple"` rejects any GPU in `dedicated_gpus`. Non-Apple brands reject `"Apple Silicon GPU"`. | When `brand === "Apple"`: if CPU starts with `"Apple"`, lock/select `"Apple Silicon GPU"`; else allow Intel integrated GPUs (`"Intel Iris Xe Graphics"`, `"Intel Graphics"`). When `brand !== "Apple"`, show `dedicated_gpus` + `integrated_gpus` excluding `"Apple Silicon GPU"`. |
| **CPU Generation** | `cpu_gen` must be `null` or integer `1..16`. | Look up selected `CpuTierOption`: if `locked_gen !== null`, set `cpu_gen = locked_gen` and disable the input; else enable input (`1..16`, defaulting to `default_gen`). |

---

## 5. Frontend-Only State (Never Sent to Backend)

Keep UI-only valuation helpers out of `PredictionRequest`:

- **`asking_price_million: number | null`**: Optional user input in millions of VND (`15.5` -> `15_500_000` VND).
- **Deal Checker Verdict** (computed client-side only when `asking_price_million !== null && asking_price_million > 0`):
  - `ask_vnd = Math.round(asking_price_million * 1_000_000)`
  - `diff_pct = ((ask_vnd - predicted_price_vnd) / predicted_price_vnd) * 100`
  - `ask_vnd < fair_price_min_vnd` → **Good Deal** (`"Giá hời"`)
  - `fair_price_min_vnd <= ask_vnd <= fair_price_max_vnd` → **Fair Price** (`"Giá hợp lý"`)
  - `ask_vnd > fair_price_max_vnd` → **Overpriced** (`"Giá cao"`)

---

## 6. Error Handling Contract for Vue

Normalize all non-2xx responses with one helper:

1. Network failure / timeout (`> 5s`): show connection banner/toast, allow immediate retry.
2. `status === 503`: mark model unavailable, disable submit button, display degraded banner.
3. `status === 422`: if `Array.isArray(body.detail)` and non-empty, display `body.detail[0].msg`; if `typeof body.detail === "string"`, display `body.detail`.
4. Any other `status >= 400`: display generic server error message with HTTP status code.
