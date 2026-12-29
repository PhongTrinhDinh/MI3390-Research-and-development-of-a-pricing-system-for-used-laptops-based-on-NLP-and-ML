# Implementation Plan: Vue SPA & FastAPI Serving Review Remediation

Source spec: [docs/api_contract.md](../docs/api_contract.md)

## Overview

Fix all seven findings uncovered during the `/ponytail-review` audit of the Gradio-to-Vue SPA migration. The work eliminates silent CPU generation mispricing on older Intel (`Gen 1–5`) and newer Ryzen (`Gen 10+`) laptops, fixes DOM value desynchronization on the `#field-cpu-gen` input when clamping or clearing values, hardens FastAPI's SPA static routes against malformed path `500` crashes, `HEAD` `405` rejections, and stale cached `index.html` bundles across deploys, trims ~130 lines of duplicated taxonomy data from `FALLBACK_TAXONOMY` with an automated drift check, drops the unused `httpx` runtime dependency from the production Docker image, and restores automated UI type-checking/testing/building in GitHub Actions CI.

## Architecture Decisions

- **Vendor-aware CPU generation reset instead of magic numeric cutoffs:** `resolveCpuGenState` will accept any integer in `1..16` for unlocked CPU tiers (matching `serving/schemas.py` and the `1 – 16` UI label). Cross-vendor generation resets (e.g., switching `Core i5` Gen 13 → `Ryzen 5` default Gen 5, or unlocking from a `locked_gen` chip) belong strictly in `reconcileCpuChange` via `forceDefault`, never in payload serialization (`buildPredictionPayload`) or summary chip rendering (`buildSpecChips`).
- **Explicit DOM input synchronization on one-way bound `<input type="number">`:** Because `#field-cpu-gen` uses one-way `:value="form.cpu_gen"` + `@change`, clamping `25 -> 16` when `form.cpu_gen` is already `16` (or resetting `"" -> default_gen` when `form.cpu_gen` is already `default_gen`) produces no Vue reactive state change. Explicitly assigning `input.value = String(props.form.cpu_gen)` right after synchronous `emit("updateCpuGen", ...)` guarantees DOM parity without fighting mid-keystroke typing.
- **Targeted `Cache-Control: no-cache` only on `index.html`:** Vite's `/assets/*` bundles are content-hashed and safe for browser caching, whereas `index.html` is unhashed and references those hashed URLs. Sending `Cache-Control: no-cache` only when `FileResponse` serves `index.html` forces revalidation across container redeploys without slowing down static JS/CSS asset loads.
- **Minimal first-paint `FALLBACK_TAXONOMY` seed + backend subset contract test:** Because `Dockerfile`'s `frontend-builder` stage isolates `frontend/`, duplicating all 17 brands and 68 series in TypeScript creates a silent maintenance trap. Keeping a compact ~35-line seed (covering `DEFAULT_FORM_STATE`, `QUICK_PRESETS`, and vendor archetypes used before `GET /api/v1/taxonomy` resolves) plus a `pytest` subset check against `get_ui_taxonomy()` cuts ~130 lines while preventing drift.
- **Parallel `frontend_test` CI job:** Running Node 22 (`npm ci`, `npm test`, `npm run build`) as a parallel job alongside Python `test` in `.github/workflows/crawler_weekly.yml` (with `pipeline: needs: [test, frontend_test]`) enforces the exact `Dockerfile` frontend build gate on every push/PR without adding wall-clock latency to CI.

## Dependency Graph

```text
Task 1: Harden FastAPI SPA routes (#3, #7)          Task 2: Fix CPU Gen pricing & DOM sync (#1, #2)
  (serving/app.py, tests/test_serving_spa.py)         (cascading.ts, useValuation.ts, SpecsForm.vue, Vitest)
                    │                                                       │
                    └───────────────────────────┬───────────────────────────┘
                                                ▼
                          Checkpoint 1: Must-Fix Bugs Verified
                                                │
                                                ▼
                     Task 3: Trim FALLBACK_TAXONOMY & add drift test (#5)
                       (frontend/src/constants/presets.ts, tests/test_serving_spa.py)
                                                │
                                                ▼
                     Task 4: Drop prod httpx & add Frontend CI job (#4, #6)
                       (requirements-serving.txt, .github/workflows/crawler_weekly.yml)
                                                │
                                                ▼
                          Checkpoint 2: Complete & Ready for Review
```

**Parallelization:** Tasks 1 and 2 touch completely disjoint backend and frontend files and can be executed in parallel. Task 3 depends on Tasks 1 and 2 (shares `tests/test_serving_spa.py` and Vitest taxonomy fixtures). Task 4 runs last so CI enforces a clean frontend build and test suite.

## Task List

Detailed task specifications, acceptance criteria, and verification commands are tracked in [tasks/todo.md](./todo.md).

### Phase 1: Must-Fix Bug & Reliability Fixes
- [x] Task 1: Harden FastAPI SPA routes for `HEAD`, malformed paths, and `index.html` cache revalidation (Issues #3, #7)
- [x] Task 2: Fix silent CPU generation override and sync `#field-cpu-gen` DOM value (Issues #1, #2)

### Checkpoint: Must-Fix Bugs Verified
- [x] Backend serving tests and frontend Vitest + `vue-tsc` pass with all 3 Must-Fix issues resolved

### Phase 2: Deduplication, Lean Packaging & CI Quality Gate
- [x] Task 3: Shrink `FALLBACK_TAXONOMY` to a minimal seed with backend drift verification (Issue #5)
- [x] Task 4: Remove unused production `httpx` dependency and enforce frontend build/tests in CI (Issues #4, #6)

### Checkpoint: Complete
- [x] Full backend `pytest` suite, frontend `vitest` suite, and production `npm run build` pass cleanly
- [x] Ready for review

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Removing `genInt < 6` / `genInt > 9` from `resolveCpuGenState` could keep an Intel generation (e.g., `13`) when switching dropdown from `Core i5` to `Ryzen 5` | Med | Compute `shouldResetGen` in `reconcileCpuChange` when `prevMeta.brand !== nextMeta.brand` or `prevMeta.locked_gen !== null`, and pass it as `forceDefault` |
| Shrinking `FALLBACK_TAXONOMY` could break existing Vitest assertions in `cascading.spec.ts` or `App.spec.ts` | Med | Retain the representative entries exercised by `DEFAULT_FORM_STATE`, all 4 `QUICK_PRESETS`, and `cascading.spec.ts` (`Apple`, `ASUS`, `Lenovo`, `Dell`, `Acer`, `Masstel`), then run `npm test` and `npm run build` |
| Adding `Cache-Control: no-cache` globally on `serve_spa_assets` would disable caching for hashed `/assets/*.js` bundles | Low | Apply `headers={"Cache-Control": "no-cache"}` only when serving `index.html`, leaving hashed static assets with default `ETag`/`Last-Modified` caching |
| Removing `httpx` from `requirements-serving.txt` could break `pytest` if local/CI test environments install `requirements-serving.txt` instead of `requirements.txt` | Low | Keep `httpx` in `requirements.txt` (used by CI `test` job and local dev) and verify `serving.app` imports cleanly without `httpx` |

## Open Questions

- None — all seven findings have verified root causes and deterministic fixes within existing API contracts (`docs/api_contract.md`).
