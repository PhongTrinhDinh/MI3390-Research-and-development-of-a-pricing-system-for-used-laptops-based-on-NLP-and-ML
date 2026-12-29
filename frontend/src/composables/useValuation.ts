import { computed, reactive, ref } from "vue";
import {
  DEFAULT_FORM_STATE,
  FALLBACK_TAXONOMY,
  QUICK_PRESETS,
} from "@/constants/presets";
import {
  ApiClientError,
  fetchHealth,
  fetchTaxonomy,
  postPrediction,
} from "@/services/api";
import type {
  ConditionToggleKey,
  HddCapacityGb,
  NormalizedApiError,
  OriginType,
  QuickPreset,
  RegionGroup,
  ServiceHealthState,
  SubmittedValuationSnapshot,
  TaxonomyResponse,
  ValuationFormState,
} from "@/types/api";
import {
  buildPredictionPayload,
  buildSpecChips,
  evaluateFormWarnings,
  getCpuGenBounds,
  getCpuGroups,
  getGpuGroups,
  getRamOptions,
  getSeriesOptions,
  isHddSupported,
  isTouchSupported,
  reconcileBrandChange,
  reconcileCpuChange,
  resolveCpuGenState,
} from "@/utils/cascading";
import { evaluateDeal } from "@/utils/dealChecker";
import { parseAskingPriceInput } from "@/utils/formatters";

export function useValuation() {
  const taxonomy = ref<TaxonomyResponse>(FALLBACK_TAXONOMY);
  const healthState = ref<ServiceHealthState>("checking");
  const healthBannerMessage = ref<string | null>(null);

  const form = reactive<ValuationFormState>({ ...DEFAULT_FORM_STATE });
  const activePresetId = ref<string | null>(null);

  const isSubmitting = ref(false);
  const submitError = ref<NormalizedApiError | null>(null);
  const submittedSnapshot = ref<SubmittedValuationSnapshot | null>(null);

  const seriesOptions = computed(() =>
    getSeriesOptions(taxonomy.value, form.brand),
  );
  const hasBrandSeries = computed(
    () => (taxonomy.value.series_by_brand[form.brand] ?? []).length > 0,
  );
  const cpuGroups = computed(() => getCpuGroups(taxonomy.value, form.brand));
  const gpuGroups = computed(() =>
    getGpuGroups(taxonomy.value, form.brand, form.cpu_tier),
  );
  const isGpuLocked = computed(() => {
    const all = gpuGroups.value.flatMap((g) => g.options);
    return all.length === 1;
  });

  const cpuGenMeta = computed(() =>
    resolveCpuGenState(
      taxonomy.value,
      form.cpu_tier,
      form.cpu_gen,
      false,
      form.brand,
    ),
  );
  const isCpuGenLocked = computed(() => cpuGenMeta.value.isLocked);
  const cpuGenBounds = computed(() =>
    getCpuGenBounds(taxonomy.value, form.brand, form.cpu_tier),
  );
  const ramOptions = computed(() =>
    getRamOptions(taxonomy.value, form.brand, form.cpu_tier),
  );
  const isTouchLocked = computed(() => !isTouchSupported(form.brand));
  const isHddLocked = computed(
    () => !isHddSupported(taxonomy.value, form.cpu_tier),
  );
  const formWarnings = computed(() =>
    evaluateFormWarnings(form, taxonomy.value),
  );

  const parsedAskingPrice = computed(() =>
    parseAskingPriceInput(form.askingPriceInput),
  );

  const currentFingerprint = computed(() => {
    const payload = buildPredictionPayload(form, taxonomy.value);
    const askKey = parsedAskingPrice.value.million ?? null;
    return JSON.stringify({ payload, askKey });
  });

  const isDirtySinceSubmit = computed(() => {
    if (!submittedSnapshot.value) {
      return false;
    }
    return submittedSnapshot.value.fingerprint !== currentFingerprint.value;
  });

  const submittedDealAssessment = computed(() => {
    const snap = submittedSnapshot.value;
    if (!snap) {
      return null;
    }
    return evaluateDeal(
      snap.response.predicted_price_vnd,
      snap.response.fair_price_min_vnd,
      snap.response.fair_price_max_vnd,
      snap.askingPriceMillion,
    );
  });

  const canSubmit = computed(
    () =>
      healthState.value === "ready" &&
      !isSubmitting.value &&
      parsedAskingPrice.value.error === null,
  );

  function clearPresetAndErrors() {
    activePresetId.value = null;
    submitError.value = null;
  }

  async function initApp(): Promise<void> {
    healthState.value = "checking";
    healthBannerMessage.value = null;

    const [healthOutcome, taxOutcome] = await Promise.allSettled([
      fetchHealth(),
      fetchTaxonomy(),
    ]);

    if (taxOutcome.status === "fulfilled") {
      taxonomy.value = taxOutcome.value;
      const reconciled = reconcileBrandChange(
        taxonomy.value,
        form,
        form.brand,
      );
      Object.assign(form, reconciled);
    }

    if (healthOutcome.status === "fulfilled") {
      const { httpStatus, body } = healthOutcome.value;
      if (httpStatus === 200 && body.model_loaded) {
        healthState.value = "ready";
        healthBannerMessage.value = null;
      } else {
        healthState.value = "degraded";
        healthBannerMessage.value =
          "Mô hình định giá hiện chưa được nạp trên máy chủ (HTTP 503). Bạn vẫn có thể xem cấu hình mẫu nhưng tạm thời chưa thể gửi yêu cầu định giá.";
      }
    } else {
      healthState.value = "offline";
      const reason =
        healthOutcome.reason instanceof ApiClientError
          ? healthOutcome.reason.normalized.message
          : "Không thể kết nối tới máy chủ định giá.";
      healthBannerMessage.value = reason;
    }
  }

  async function retryHealthCheck(): Promise<void> {
    await initApp();
  }

  function selectBrand(nextBrand: string): void {
    clearPresetAndErrors();
    const reconciled = reconcileBrandChange(taxonomy.value, form, nextBrand);
    Object.assign(form, reconciled);
  }

  function selectSeries(nextSeries: string | null): void {
    clearPresetAndErrors();
    form.series = nextSeries;
  }

  function selectCpuTier(nextCpu: string): void {
    clearPresetAndErrors();
    const reconciled = reconcileCpuChange(taxonomy.value, form, nextCpu);
    Object.assign(form, reconciled);
  }

  function setCpuGen(nextGen: number): void {
    if (isCpuGenLocked.value) {
      return;
    }
    clearPresetAndErrors();
    const bounds = cpuGenBounds.value;
    const defaultGen =
      bounds.max === 10 ? 10 : (cpuGenMeta.value.meta?.default_gen ?? 12);
    const base = Number.isFinite(nextGen) ? Math.round(nextGen) : defaultGen;
    form.cpu_gen = Math.min(bounds.max, Math.max(bounds.min, base));
  }

  function selectGpu(nextGpu: string): void {
    clearPresetAndErrors();
    form.gpu_chip = nextGpu;
  }

  function selectRam(nextRam: number): void {
    clearPresetAndErrors();
    form.ram_gb = nextRam;
  }

  function selectSsd(nextSsd: number): void {
    clearPresetAndErrors();
    form.ssd_gb = nextSsd;
  }

  function setScreenSize(nextSize: number): void {
    clearPresetAndErrors();
    form.screen_size_inch = Math.min(
      18.5,
      Math.max(10.0, Number(nextSize.toFixed(1))),
    );
  }

  function selectResolution(nextRes: string): void {
    clearPresetAndErrors();
    form.resolution = nextRes;
  }

  function toggleCondition(key: ConditionToggleKey): void {
    if (key === "is_touch" && isTouchLocked.value) {
      return;
    }
    clearPresetAndErrors();
    form[key] = !form[key];
  }

  function selectOrigin(nextOrigin: OriginType): void {
    clearPresetAndErrors();
    form.origin_type = nextOrigin;
  }

  function selectRegion(nextRegion: RegionGroup): void {
    clearPresetAndErrors();
    form.region_group = nextRegion;
  }

  function selectHdd(nextHdd: HddCapacityGb): void {
    if (isHddLocked.value) {
      return;
    }
    clearPresetAndErrors();
    form.hdd_gb = nextHdd;
  }

  function setAskingPriceInput(raw: string): void {
    clearPresetAndErrors();
    form.askingPriceInput = raw;
  }

  function applyPreset(presetOrId: QuickPreset | string): void {
    const preset =
      typeof presetOrId === "string"
        ? QUICK_PRESETS.find((p) => p.id === presetOrId)
        : presetOrId;
    if (!preset) {
      return;
    }

    submitError.value = null;
    const { asking_price_million, ...hardwareAndCondition } = preset.values;
    const { cpuGen } = resolveCpuGenState(
      taxonomy.value,
      hardwareAndCondition.cpu_tier,
      hardwareAndCondition.cpu_gen,
      false,
      hardwareAndCondition.brand,
    );

    Object.assign(form, {
      ...hardwareAndCondition,
      cpu_gen: cpuGen,
      askingPriceInput: String(asking_price_million),
    });
    activePresetId.value = preset.id;
  }

  function resetForm(): void {
    submitError.value = null;
    activePresetId.value = null;
    Object.assign(form, { ...DEFAULT_FORM_STATE });
    const reconciled = reconcileBrandChange(taxonomy.value, form, form.brand);
    Object.assign(form, reconciled);
    submittedSnapshot.value = null;
  }

  async function submitValuation(): Promise<boolean> {
    submitError.value = null;

    if (parsedAskingPrice.value.error !== null) {
      return false;
    }
    if (healthState.value !== "ready") {
      return false;
    }

    const payload = buildPredictionPayload(form, taxonomy.value);
    const askingMillion = parsedAskingPrice.value.million;
    const fingerprint = JSON.stringify({ payload, askKey: askingMillion });
    const chips = buildSpecChips(form, taxonomy.value);

    isSubmitting.value = true;
    try {
      const response = await postPrediction(payload);
      const previousPredictedVnd =
        submittedSnapshot.value?.response.predicted_price_vnd ?? null;

      submittedSnapshot.value = {
        response,
        previousPredictedVnd,
        primaryChips: chips.primaryChips,
        conditionChips: chips.conditionChips,
        askingPriceMillion: askingMillion,
        fingerprint,
      };
      return true;
    } catch (err) {
      const normalized =
        err instanceof ApiClientError
          ? err.normalized
          : {
              kind: "network" as const,
              status: null,
              message: "Không thể kết nối tới dịch vụ định giá.",
            };

      if (normalized.status === 503 || normalized.kind === "unavailable") {
        healthState.value = "degraded";
        healthBannerMessage.value = normalized.message;
      }
      submitError.value = normalized;
      return false;
    } finally {
      isSubmitting.value = false;
    }
  }

  return {
    taxonomy,
    healthState,
    healthBannerMessage,
    form,
    activePresetId,
    isSubmitting,
    submitError,
    submittedSnapshot,
    seriesOptions,
    hasBrandSeries,
    cpuGroups,
    gpuGroups,
    ramOptions,
    cpuGenBounds,
    isGpuLocked,
    isCpuGenLocked,
    isTouchLocked,
    isHddLocked,
    formWarnings,
    parsedAskingPrice,
    isDirtySinceSubmit,
    submittedDealAssessment,
    canSubmit,
    initApp,
    retryHealthCheck,
    selectBrand,
    selectSeries,
    selectCpuTier,
    setCpuGen,
    selectGpu,
    selectRam,
    selectSsd,
    setScreenSize,
    selectResolution,
    toggleCondition,
    selectOrigin,
    selectRegion,
    selectHdd,
    setAskingPriceInput,
    applyPreset,
    resetForm,
    submitValuation,
  };
}
