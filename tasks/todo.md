# Task Breakdown: Vue SPA & FastAPI Serving Review Remediation

Plan document: [tasks/plan.md](./plan.md)

---

## Task 1: Harden FastAPI SPA routes for `HEAD`, malformed paths, and `index.html` cache revalidation

**Description:** Update `serve_spa_root` and `serve_spa_assets` in `serving/app.py` to support both `GET` and `HEAD` HTTP methods (fixing `405 Method Not Allowed` on uptime probes and `curl -I`), catch `(OSError, ValueError)` around filesystem path resolution and file checks (turning null-byte `/%00` and overlong Linux path probes into clean `404` JSON responses instead of `500` tracebacks), and attach `Cache-Control: no-cache` exclusively when serving `index.html` so browsers revalidate entrypoint HTML across container deploys while still caching hashed `/assets/*` bundles.

**Acceptance criteria:**
- [x] `HEAD /` and `HEAD /assets/<file>` return `200 OK` when built (and `404` when missing), matching `GET`.
- [x] `GET /%00` and overlong path segments (e.g., 300-char segment) return `404` `{"detail": "Not Found"}` instead of `500 Internal Server Error`.
- [x] `GET /` and SPA fallback routes serving `index.html` include `Cache-Control: no-cache`, while static asset responses (`/assets/app.js`) do not force `no-cache`.

**Verification:**
- [x] Tests pass: `.venv\Scripts\python.exe -m pytest tests/test_serving_spa.py tests/test_serving_api.py -q`
- [x] Build succeeds: `.venv\Scripts\python.exe -c "import serving.app"`
- [x] Manual check: Verify via `TestClient(app, raise_server_exceptions=False)` that `HEAD /` is `200`, `GET /%00` is `404`, and `GET /` has header `cache-control == "no-cache"`.

**Dependencies:** None

**Files likely touched:**
- `serving/app.py`
- `tests/test_serving_spa.py`

**Estimated scope:** Small (2 files)

---

## Task 2: Fix silent CPU generation override and sync `#field-cpu-gen` DOM value

**Description:** Remove the hardcoded `genInt < 6` (`Core i*`) and `genInt > 9` (`Ryzen`) silent overrides from `resolveCpuGenState` in `frontend/src/utils/cascading.ts` so valid user-entered generations `1..16` are sent accurately in `buildPredictionPayload` and displayed in `buildSpecChips`. Move cross-vendor / unlock generation resets into `reconcileCpuChange` (setting `forceDefault = true` when switching CPU brand or unlocking from a `locked_gen` chip). Update `setCpuGen` in `frontend/src/composables/useValuation.ts` to fall back to the active tier's `default_gen` on empty/`NaN` input while clamping numeric entries to `1..16`, and update `onCpuGenInput` in `frontend/src/components/SpecsForm.vue` to write `String(props.form.cpu_gen)` back to the `<input>` element so cleared or clamped values never leave stale text on screen.

**Acceptance criteria:**
- [x] Submitting `Core i5` with `cpu_gen = 4` and `Ryzen 5` with `cpu_gen = 10` sends `cpu_gen: 4` and `cpu_gen: 10` in `POST /api/v1/predictions` and renders `Core i5 Gen 4` / `Ryzen 5 Gen 10` in `buildSpecChips`.
- [x] Switching CPU tier across vendors (e.g., `Core i5` Gen 13 or Gen 8 → `Ryzen 5`) or from a locked-gen CPU resets `cpu_gen` to the new tier's `default_gen`, while same-vendor unlocked switches (`Core i5` Gen 4 → `Core i7`) preserve `4`.
- [x] Typing `25` when `form.cpu_gen` is already `16` (or clearing `""` when `form.cpu_gen` is already `12`) immediately updates `#field-cpu-gen`'s DOM `.value` back to `"16"` (or `"12"`).

**Verification:**
- [x] Tests pass: `npm --prefix frontend test`
- [x] Build succeeds: `npm --prefix frontend run type-check`
- [x] Manual check: Confirm in Vitest DOM test (`App.spec.ts`) that `#field-cpu-gen` `.element.value` equals `"16"` after entering `"25"` on a Gen-16 state, `"12"` after clearing `""` on a Gen-12 state, and submits `cpu_gen: 4` when `"4"` is entered on `Core i5`.

**Dependencies:** None

**Files likely touched:**
- `frontend/src/utils/cascading.ts`
- `frontend/src/composables/useValuation.ts`
- `frontend/src/components/SpecsForm.vue`
- `frontend/src/__tests__/cascading.spec.ts`
- `frontend/src/__tests__/App.spec.ts`

**Estimated scope:** Medium (5 files)

---

## Checkpoint: After Tasks 1–2 (Must-Fix Bugs Verified)
- [x] Backend serving tests pass (`pytest tests/test_serving_spa.py tests/test_serving_api.py -q`)
- [x] Frontend unit tests and TypeScript build check pass (`npm --prefix frontend test` and `npm --prefix frontend run type-check`)
- [x] All three Must-Fix findings (#1, #2, #3) and `index.html` caching (#7) are verified by automated regression tests

---

## Task 3: Shrink `FALLBACK_TAXONOMY` to a minimal seed with backend drift verification

**Description:** Trim the 166-line hand-copied taxonomy dictionary in `frontend/src/constants/presets.ts` down to a compact ~35-line first-paint seed containing only the brands, series, CPU tiers, GPUs, RAM/SSD/HDD capacities, and resolutions needed by `DEFAULT_FORM_STATE`, `QUICK_PRESETS`, and vendor cascading archetypes before `GET /api/v1/taxonomy` loads on boot. Add a contract test in `tests/test_serving_spa.py` verifying that every brand, series, CPU tier (`name`, `brand`, `locked_gen`, `default_gen`), GPU, capacity, and resolution present in `presets.ts` exists identically in `get_ui_taxonomy()` so seed data and presets can never silently drift from `docs/taxonomy_dictionary.json`.

**Acceptance criteria:**
- [x] `FALLBACK_TAXONOMY` in `frontend/src/constants/presets.ts` is reduced by at least 110 lines while keeping `DEFAULT_FORM_STATE` and all 4 `QUICK_PRESETS` valid.
- [x] A `pytest` contract test in `tests/test_serving_spa.py` parses/validates `FALLBACK_TAXONOMY` (or preset values) in `frontend/src/constants/presets.ts` against `get_ui_taxonomy()` and fails if any seed entry diverges from `docs/taxonomy_dictionary.json`.
- [x] All existing and new Vitest tests in `frontend/src/__tests__/` pass without modification to production cascading behavior.

**Verification:**
- [x] Tests pass: `.venv\Scripts\python.exe -m pytest tests/test_serving_spa.py -q` and `npm --prefix frontend test`
- [x] Build succeeds: `npm --prefix frontend run build`
- [x] Manual check: Confirm `git diff --stat frontend/src/constants/presets.ts` shows >110 net lines removed.

**Dependencies:** Task 1, Task 2

**Files likely touched:**
- `frontend/src/constants/presets.ts`
- `tests/test_serving_spa.py`

**Estimated scope:** Small (2 files)

---

## Task 4: Remove unused production `httpx` dependency and enforce frontend build/tests in CI

**Description:** Delete the unused `httpx>=0.27.0,<1.0.0` line from `requirements-serving.txt` (leaving `httpx` in `requirements.txt` for `FastAPI.TestClient` in `pytest`). Update `.github/workflows/crawler_weekly.yml` to add a `frontend_test` job using `actions/setup-node@v4` (Node `22`, npm cache on `frontend/package-lock.json`) that executes `npm ci`, `npm test`, and `npm run build` inside `frontend/`, and update the `pipeline` job's `needs` array to `[test, frontend_test]` so broken TypeScript or Vue changes cannot pass CI or trigger weekly deployments.

**Acceptance criteria:**
- [x] `httpx` is absent from `requirements-serving.txt` and still present in `requirements.txt`.
- [x] `.github/workflows/crawler_weekly.yml` defines a `frontend_test` job running `npm ci`, `npm test`, and `npm run build` in `frontend/` on Node 22, and `pipeline` depends on `needs: [test, frontend_test]`.
- [x] YAML syntax of `.github/workflows/crawler_weekly.yml` parses cleanly without errors.

**Verification:**
- [x] Tests pass: `.venv\Scripts\python.exe -m pytest tests/ -q` and `npm --prefix frontend test`
- [x] Build succeeds: `npm --prefix frontend run build`
- [x] Manual check: Validate `.github/workflows/crawler_weekly.yml` structure and verify zero `httpx` imports exist across `serving/` and `src/`.

**Dependencies:** Task 2, Task 3

**Files likely touched:**
- `requirements-serving.txt`
- `.github/workflows/crawler_weekly.yml`

**Estimated scope:** Small (2 files)

---

## Checkpoint: After Tasks 3–4 (Complete)
- [x] Full Python test suite passes (`.venv\Scripts\python.exe -m pytest tests/ -q`)
- [x] Full frontend test suite passes (`npm --prefix frontend test`)
- [x] Production frontend bundle compiles cleanly (`npm --prefix frontend run build`)
- [x] All 7 review findings resolved; review changes with human before committing
