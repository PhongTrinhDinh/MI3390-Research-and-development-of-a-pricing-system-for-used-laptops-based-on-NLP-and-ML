import { CONDITION_TOGGLES, ORIGIN_OPTIONS, REGION_OPTIONS } from "@/constants/presets";
import type {
  CpuTierOption,
  HddCapacityGb,
  PredictionRequest,
  TaxonomyResponse,
  ValuationFormState,
} from "@/types/api";
import { formatCompactStorageGb } from "@/utils/formatters";

export interface SoftWarningItem {
  code: string;
  message: string;
}

export interface SeriesSelectOption {
  label: string;
  value: string | null;
}

export interface CpuOptionGroup {
  brand: string;
  options: CpuTierOption[];
}

export interface GpuOptionGroup {
  label: string;
  options: string[];
}

export function getSeriesOptions(
  taxonomy: TaxonomyResponse,
  brand: string,
): SeriesSelectOption[] {
  const list = taxonomy.series_by_brand[brand] ?? [];
  return [
    ...list.map((s) => ({ label: s, value: s })),
    { label: "Không rõ / Dòng khác", value: null },
  ];
}

export function getCpuOptions(
  taxonomy: TaxonomyResponse,
  brand: string,
): CpuTierOption[] {
  if (brand === "Apple") {
    const appleCpus = taxonomy.cpu_tiers.filter((t) => t.brand === "Apple");
    const intelMacCpus = taxonomy.cpu_tiers.filter(
      (t) => t.brand === "Intel" && t.name.startsWith("Core i"),
    );
    return [...appleCpus, ...intelMacCpus];
  }
  return taxonomy.cpu_tiers.filter((t) => t.brand !== "Apple");
}

export function getCpuGroups(
  taxonomy: TaxonomyResponse,
  brand: string,
): CpuOptionGroup[] {
  const allowed = getCpuOptions(taxonomy, brand);
  const groups = new Map<string, CpuTierOption[]>();
  for (const tier of allowed) {
    const bucket = groups.get(tier.brand);
    if (bucket) {
      bucket.push(tier);
    } else {
      groups.set(tier.brand, [tier]);
    }
  }
  return Array.from(groups.entries()).map(([vendor, options]) => ({
    brand: vendor,
    options,
  }));
}

export function getGpuGroups(
  taxonomy: TaxonomyResponse,
  brand: string,
  cpuTier: string,
): GpuOptionGroup[] {
  if (brand === "Apple") {
    if (cpuTier.startsWith("Apple")) {
      const appleGpu = taxonomy.integrated_gpus.filter(
        (g) => g === "Apple Silicon GPU",
      );
      return [
        {
          label: "Apple Silicon",
          options: appleGpu.length > 0 ? appleGpu : ["Apple Silicon GPU"],
        },
      ];
    }
    const intelMacGpus = taxonomy.integrated_gpus.filter(
      (g) => g === "Intel Iris Xe Graphics" || g === "Intel Graphics",
    );
    return [
      {
        label: "Card tích hợp (Intel Mac)",
        options:
          intelMacGpus.length > 0
            ? intelMacGpus
            : ["Intel Iris Xe Graphics", "Intel Graphics"],
      },
    ];
  }

  const cpuBrand = taxonomy.cpu_tiers.find((t) => t.name === cpuTier)?.brand;
  if (cpuBrand === "Qualcomm") {
    const adreno = taxonomy.integrated_gpus.filter(
      (g) => g === "Qualcomm Adreno",
    );
    return [
      {
        label: "Card tích hợp (Qualcomm)",
        options: adreno.length > 0 ? adreno : ["Qualcomm Adreno"],
      },
    ];
  }

  const integrated = taxonomy.integrated_gpus.filter((g) => {
    if (g === "Apple Silicon GPU" || g === "Qualcomm Adreno") {
      return false;
    }
    const low = g.toLowerCase();
    if (cpuBrand === "Intel") {
      return low.includes("intel");
    }
    if (cpuBrand === "AMD") {
      return low.includes("radeon");
    }
    return true;
  });
  return [
    {
      label: "Card tích hợp (Integrated)",
      options: integrated,
    },
    {
      label: "Card rời (Dedicated)",
      options: [...taxonomy.dedicated_gpus],
    },
  ];
}

export function getRamOptions(
  taxonomy: TaxonomyResponse,
  _brand: string,
  cpuTier: string,
): number[] {
  const isAppleM345ProMax = /^apple\s*m[345]\s+(pro|max)$/i.test(cpuTier);
  const filtered = taxonomy.ram_options_gb.filter((gb) => {
    if ((gb === 18 || gb === 36) && !isAppleM345ProMax) {
      return false;
    }
    if ((cpuTier === "Apple M1" || cpuTier === "Apple A18 Pro") && gb > 16) {
      return false;
    }
    if ((cpuTier === "Apple M2" || cpuTier === "Apple M3") && gb > 24) {
      return false;
    }
    return true;
  });
  return filtered.length > 0 ? filtered : [...taxonomy.ram_options_gb];
}

export function isTouchSupported(brand: string): boolean {
  return brand !== "Apple";
}

export function isHddSupported(
  taxonomy: TaxonomyResponse,
  cpuTier: string,
): boolean {
  const cpuBrand = taxonomy.cpu_tiers.find((t) => t.name === cpuTier)?.brand;
  return cpuBrand !== "Apple" && cpuBrand !== "Qualcomm";
}

export function getCpuGenBounds(
  taxonomy: TaxonomyResponse,
  brand: string,
  cpuTier: string,
): { min: number; max: number } {
  const cpuBrand = taxonomy.cpu_tiers.find((t) => t.name === cpuTier)?.brand;
  if (brand === "Apple" && cpuBrand === "Intel" && /^core\s*i[3579]$/i.test(cpuTier)) {
    return { min: 1, max: 10 };
  }
  return { min: 1, max: 16 };
}

function pickNearestValidRam(currentRam: number, validOptions: number[]): number {
  if (validOptions.includes(currentRam)) {
    return currentRam;
  }
  let best = validOptions[0] ?? currentRam;
  let bestDist = Math.abs(best - currentRam);
  for (const opt of validOptions) {
    const dist = Math.abs(opt - currentRam);
    if (dist < bestDist || (dist === bestDist && opt < best)) {
      best = opt;
      bestDist = dist;
    }
  }
  return best;
}

export function getFlatGpuOptions(
  taxonomy: TaxonomyResponse,
  brand: string,
  cpuTier: string,
): string[] {
  return getGpuGroups(taxonomy, brand, cpuTier).flatMap((g) => g.options);
}

export function defaultGpuForCpu(
  brand: string,
  cpuTier: string,
  validGpus: string[],
): string {
  const low = cpuTier.toLowerCase();
  let preferred = "Intel Iris Xe Graphics";
  if (brand === "Apple") {
    preferred = low.startsWith("apple")
      ? "Apple Silicon GPU"
      : "Intel Iris Xe Graphics";
  } else if (low.includes("ryzen")) {
    preferred = "AMD Radeon Graphics";
  } else if (low.includes("snapdragon")) {
    preferred = "Qualcomm Adreno";
  } else if (low.includes("ultra")) {
    preferred = "Intel Arc Graphics";
  }

  if (validGpus.includes(preferred)) {
    return preferred;
  }
  return validGpus[0] ?? "";
}

export function resolveCpuGenState(
  taxonomy: TaxonomyResponse,
  cpuTier: string,
  currentGen: number | null | undefined,
  forceDefault = false,
  brand?: string,
): { cpuGen: number; isLocked: boolean; meta: CpuTierOption | undefined } {
  const meta = taxonomy.cpu_tiers.find((t) => t.name === cpuTier);
  if (!meta) {
    return { cpuGen: 12, isLocked: false, meta: undefined };
  }

  if (meta.locked_gen !== null) {
    return { cpuGen: meta.locked_gen, isLocked: true, meta };
  }

  const isIntelMac =
    brand === "Apple" &&
    meta.brand === "Intel" &&
    /^core\s*i[3579]$/i.test(cpuTier);
  const maxGen = isIntelMac ? 10 : 16;
  const defaultGen = isIntelMac ? 10 : meta.default_gen;
  if (forceDefault || currentGen === null || currentGen === undefined) {
    return { cpuGen: defaultGen, isLocked: false, meta };
  }

  const genInt = Math.round(currentGen);
  if (!Number.isFinite(genInt) || genInt < 1 || genInt > maxGen) {
    return { cpuGen: defaultGen, isLocked: false, meta };
  }

  return { cpuGen: genInt, isLocked: false, meta };
}

export function reconcileBrandChange(
  taxonomy: TaxonomyResponse,
  current: Pick<
    ValuationFormState,
    "brand" | "series" | "cpu_tier" | "cpu_gen" | "gpu_chip"
  > &
    Partial<
      Pick<ValuationFormState, "ram_gb" | "hdd_gb" | "is_touch" | "resolution">
    >,
  nextBrand: string,
): Pick<
  ValuationFormState,
  "brand" | "series" | "cpu_tier" | "cpu_gen" | "gpu_chip"
> &
  Partial<
    Pick<ValuationFormState, "ram_gb" | "hdd_gb" | "is_touch" | "resolution">
  > {
  const brandSeries = taxonomy.series_by_brand[nextBrand] ?? [];
  let nextSeries: string | null;
  if (brandSeries.length === 0) {
    nextSeries = null;
  } else if (current.series !== null && brandSeries.includes(current.series)) {
    nextSeries = current.series;
  } else if (current.brand === nextBrand && current.series === null) {
    nextSeries = null;
  } else {
    nextSeries = brandSeries[0] ?? null;
  }

  const validCpuNames = getCpuOptions(taxonomy, nextBrand).map((c) => c.name);
  const switchedIntoApple =
    nextBrand === "Apple" && current.brand !== "Apple";
  const keepCpu =
    validCpuNames.includes(current.cpu_tier) &&
    !(switchedIntoApple && !current.cpu_tier.startsWith("Apple"));

  const preferredCpu = nextBrand === "Apple" ? "Apple M3" : "Core i5";
  const fallbackCpu = validCpuNames.includes(preferredCpu)
    ? preferredCpu
    : (validCpuNames[0] ?? current.cpu_tier);
  const nextCpu = keepCpu ? current.cpu_tier : fallbackCpu;

  const { cpuGen: nextGen } = resolveCpuGenState(
    taxonomy,
    nextCpu,
    current.cpu_gen,
    !keepCpu,
    nextBrand,
  );

  const validGpus = getFlatGpuOptions(taxonomy, nextBrand, nextCpu);
  const nextGpu = validGpus.includes(current.gpu_chip)
    ? current.gpu_chip
    : defaultGpuForCpu(nextBrand, nextCpu, validGpus);

  const result: Pick<
    ValuationFormState,
    "brand" | "series" | "cpu_tier" | "cpu_gen" | "gpu_chip"
  > &
    Partial<
      Pick<ValuationFormState, "ram_gb" | "hdd_gb" | "is_touch" | "resolution">
    > = {
    brand: nextBrand,
    series: nextSeries,
    cpu_tier: nextCpu,
    cpu_gen: nextGen,
    gpu_chip: nextGpu,
  };

  if (current.ram_gb !== undefined) {
    result.ram_gb = pickNearestValidRam(
      current.ram_gb,
      getRamOptions(taxonomy, nextBrand, nextCpu),
    );
  }
  if (current.is_touch !== undefined && !isTouchSupported(nextBrand)) {
    result.is_touch = false;
  }
  if (current.hdd_gb !== undefined && !isHddSupported(taxonomy, nextCpu)) {
    result.hdd_gb = 0 as HddCapacityGb;
  }
  if (current.resolution !== undefined) {
    const validRes = taxonomy.resolutions.map((r) => r.name);
    if (validRes.length > 0 && !validRes.includes(current.resolution)) {
      result.resolution = validRes.includes("FHD") ? "FHD" : validRes[0];
    }
  }

  return result;
}

export function reconcileCpuChange(
  taxonomy: TaxonomyResponse,
  current: Pick<
    ValuationFormState,
    "brand" | "cpu_tier" | "cpu_gen" | "gpu_chip"
  > &
    Partial<Pick<ValuationFormState, "ram_gb" | "hdd_gb">>,
  nextCpu: string,
): Pick<ValuationFormState, "cpu_tier" | "cpu_gen" | "gpu_chip"> &
  Partial<Pick<ValuationFormState, "ram_gb" | "hdd_gb">> {
  const prevMeta = taxonomy.cpu_tiers.find((t) => t.name === current.cpu_tier);
  const nextMeta = taxonomy.cpu_tiers.find((t) => t.name === nextCpu);
  const shouldResetGen = Boolean(
    prevMeta &&
      nextMeta &&
      (prevMeta.brand !== nextMeta.brand || prevMeta.locked_gen !== null),
  );
  const { cpuGen: nextGen } = resolveCpuGenState(
    taxonomy,
    nextCpu,
    current.cpu_gen,
    shouldResetGen,
    current.brand,
  );
  const validGpus = getFlatGpuOptions(taxonomy, current.brand, nextCpu);
  const nextGpu = validGpus.includes(current.gpu_chip)
    ? current.gpu_chip
    : defaultGpuForCpu(current.brand, nextCpu, validGpus);

  const result: Pick<ValuationFormState, "cpu_tier" | "cpu_gen" | "gpu_chip"> &
    Partial<Pick<ValuationFormState, "ram_gb" | "hdd_gb">> = {
    cpu_tier: nextCpu,
    cpu_gen: nextGen,
    gpu_chip: nextGpu,
  };

  if (current.ram_gb !== undefined) {
    result.ram_gb = pickNearestValidRam(
      current.ram_gb,
      getRamOptions(taxonomy, current.brand, nextCpu),
    );
  }
  if (current.hdd_gb !== undefined && !isHddSupported(taxonomy, nextCpu)) {
    result.hdd_gb = 0 as HddCapacityGb;
  }

  return result;
}

const THIN_SERIES_HINT = new Set([
  "MacBook Air",
  "MacBook Neo",
  "Zenbook",
  "XPS",
  "Gram",
  "Swift",
  "Spectre",
  "Dragonfly",
  "MateBook",
  "Surface Pro",
  "Surface Laptop",
]);

export function evaluateFormWarnings(
  form: ValuationFormState,
  taxonomy: TaxonomyResponse,
): SoftWarningItem[] {
  const warnings: SoftWarningItem[] = [];
  const cpuBrand = taxonomy.cpu_tiers.find((t) => t.name === form.cpu_tier)?.brand ?? "";
  const cpuLow = form.cpu_tier.toLowerCase();
  const gpuLow = form.gpu_chip.toLowerCase();
  const { cpuGen: effGen } = resolveCpuGenState(
    taxonomy,
    form.cpu_tier,
    form.cpu_gen,
    false,
    form.brand,
  );

  if (form.is_like_new && form.is_repaired) {
    warnings.push({
      code: "S1_LIKE_NEW_AND_REPAIRED",
      message:
        "Máy vừa đánh dấu 'Like New 99%' vừa đánh dấu 'Đã sửa chữa' — kết quả định giá có thể kém tin cậy.",
    });
  }

  if (
    gpuLow.includes("rtx") &&
    ((cpuBrand === "Intel" && /^core\s*i[3579]$/.test(cpuLow) && effGen <= 7) ||
      (cpuBrand === "AMD" && !cpuLow.includes("ai") && effGen <= 2))
  ) {
    warnings.push({
      code: "S2_OLD_CPU_MODERN_RTX",
      message: `CPU đời cũ ('${form.cpu_tier}' Gen ${effGen}) ít khi đi cùng card đồ họa '${form.gpu_chip}'.`,
    });
  }

  if (
    (form.gpu_chip === "Intel Iris Xe Graphics" &&
      cpuBrand === "Intel" &&
      /^core\s*i[3579]$/.test(cpuLow) &&
      effGen < 11) ||
    (form.gpu_chip === "Intel Arc Graphics" &&
      cpuBrand === "Intel" &&
      /^core\s*i[3579]$/.test(cpuLow))
  ) {
    warnings.push({
      code: "S3_IGPU_CPU_GEN_MISMATCH",
      message: `Card tích hợp '${form.gpu_chip}' thường không đi kèm '${form.cpu_tier}' Gen ${effGen}.`,
    });
  }

  const isFlagshipRtx =
    form.gpu_chip === "NVIDIA GeForce RTX 4080" ||
    form.gpu_chip === "NVIDIA GeForce RTX 4090";
  const isThinFormFactor =
    form.screen_size_inch < 14.0 ||
    (form.series !== null && THIN_SERIES_HINT.has(form.series));
  const isModernSsdEra =
    (cpuBrand === "Intel" && (effGen >= 13 || cpuLow.includes("ultra"))) ||
    (cpuBrand === "AMD" && effGen >= 7);

  if ((isFlagshipRtx && isThinFormFactor) || (isModernSsdEra && form.hdd_gb > 0)) {
    warnings.push({
      code: "S4_FORM_FACTOR_HDD_OR_TGP_MISMATCH",
      message:
        isModernSsdEra && form.hdd_gb > 0
          ? "Laptop đời mới hiếm khi còn sử dụng ổ cứng cơ HDD."
          : `Máy mỏng nhẹ hoặc màn hình nhỏ (<14") hiếm khi trang bị '${form.gpu_chip}'.`,
    });
  }

  if (
    (form.series === "MacBook Air" &&
      (cpuLow.includes("pro") || cpuLow.includes("max"))) ||
    (form.series === "MacBook Neo" && form.cpu_tier !== "Apple A18 Pro")
  ) {
    warnings.push({
      code: "S5_SERIES_CHIP_TIER_MISMATCH",
      message: `Dòng '${form.series}' không có phiên bản cấu hình tiêu chuẩn dùng chip '${form.cpu_tier}'.`,
    });
  }

  return warnings;
}

export function buildPredictionPayload(
  form: ValuationFormState,
  taxonomy: TaxonomyResponse,
): PredictionRequest {
  const { cpuGen } = resolveCpuGenState(
    taxonomy,
    form.cpu_tier,
    form.cpu_gen,
    false,
    form.brand,
  );
  const clampedScreen = Math.min(
    18.5,
    Math.max(10.0, Number(form.screen_size_inch.toFixed(1))),
  );

  return {
    brand: form.brand,
    series: form.series,
    cpu_tier: form.cpu_tier,
    cpu_gen: cpuGen,
    gpu_chip: form.gpu_chip,
    ram_gb: Number(form.ram_gb),
    ssd_gb: Number(form.ssd_gb),
    hdd_gb: form.hdd_gb,
    screen_size_inch: clampedScreen,
    resolution: form.resolution,
    touch_sensitive: form.is_touch ? "touch" : "no_touch",
    origin_type: form.origin_type,
    region_group: form.region_group,
    has_warranty: Boolean(form.has_warranty),
    has_bundle: Boolean(form.has_bundle),
    is_like_new: Boolean(form.is_like_new),
    is_repaired: Boolean(form.is_repaired),
    seller_sold_count: 0,
  };
}

export function buildSpecChips(
  form: ValuationFormState,
  taxonomy: TaxonomyResponse,
): { primaryChips: string[]; conditionChips: string[] } {
  const { cpuGen, isLocked } = resolveCpuGenState(
    taxonomy,
    form.cpu_tier,
    form.cpu_gen,
    false,
    form.brand,
  );
  const cpuLabel = isLocked ? form.cpu_tier : `${form.cpu_tier} Gen ${cpuGen}`;
  const modelChip = form.series ? `${form.brand} ${form.series}` : form.brand;

  const primaryChips: string[] = [
    modelChip,
    cpuLabel,
    form.gpu_chip,
    `RAM ${formatCompactStorageGb(form.ram_gb)}`,
    `SSD ${formatCompactStorageGb(form.ssd_gb)}`,
    `${form.screen_size_inch.toFixed(1)}" ${form.resolution}`,
  ];

  if (form.hdd_gb > 0) {
    primaryChips.push(`+HDD ${formatCompactStorageGb(form.hdd_gb)}`);
  }

  const conditionChips: string[] = [];
  for (const item of CONDITION_TOGGLES) {
    if (form[item.key]) {
      conditionChips.push(item.label);
    }
  }

  const originMeta = ORIGIN_OPTIONS.find((o) => o.value === form.origin_type);
  if (originMeta && originMeta.value !== "unknown") {
    conditionChips.push(originMeta.label);
  }

  const regionMeta = REGION_OPTIONS.find((r) => r.value === form.region_group);
  if (regionMeta) {
    conditionChips.push(regionMeta.shortLabel);
  }

  return { primaryChips, conditionChips };
}
