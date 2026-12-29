import { CONDITION_TOGGLES, ORIGIN_OPTIONS, REGION_OPTIONS } from "@/constants/presets";
import type {
  CpuTierOption,
  PredictionRequest,
  TaxonomyResponse,
  ValuationFormState,
} from "@/types/api";
import { formatCompactStorageGb } from "@/utils/formatters";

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

  const integrated = taxonomy.integrated_gpus.filter(
    (g) => g !== "Apple Silicon GPU",
  );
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
): { cpuGen: number; isLocked: boolean; meta: CpuTierOption | undefined } {
  const meta = taxonomy.cpu_tiers.find((t) => t.name === cpuTier);
  if (!meta) {
    return { cpuGen: 12, isLocked: false, meta: undefined };
  }

  if (meta.locked_gen !== null) {
    return { cpuGen: meta.locked_gen, isLocked: true, meta };
  }

  const defaultGen = meta.default_gen;
  if (forceDefault || currentGen === null || currentGen === undefined) {
    return { cpuGen: defaultGen, isLocked: false, meta };
  }

  const genInt = Math.round(currentGen);
  if (!Number.isFinite(genInt) || genInt < 1 || genInt > 16) {
    return { cpuGen: defaultGen, isLocked: false, meta };
  }

  return { cpuGen: genInt, isLocked: false, meta };
}

export function reconcileBrandChange(
  taxonomy: TaxonomyResponse,
  current: Pick<
    ValuationFormState,
    "brand" | "series" | "cpu_tier" | "cpu_gen" | "gpu_chip"
  >,
  nextBrand: string,
): Pick<
  ValuationFormState,
  "brand" | "series" | "cpu_tier" | "cpu_gen" | "gpu_chip"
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
  );

  const validGpus = getFlatGpuOptions(taxonomy, nextBrand, nextCpu);
  const nextGpu = validGpus.includes(current.gpu_chip)
    ? current.gpu_chip
    : defaultGpuForCpu(nextBrand, nextCpu, validGpus);

  return {
    brand: nextBrand,
    series: nextSeries,
    cpu_tier: nextCpu,
    cpu_gen: nextGen,
    gpu_chip: nextGpu,
  };
}

export function reconcileCpuChange(
  taxonomy: TaxonomyResponse,
  current: Pick<
    ValuationFormState,
    "brand" | "cpu_tier" | "cpu_gen" | "gpu_chip"
  >,
  nextCpu: string,
): Pick<ValuationFormState, "cpu_tier" | "cpu_gen" | "gpu_chip"> {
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
  );
  const validGpus = getFlatGpuOptions(taxonomy, current.brand, nextCpu);
  const nextGpu = validGpus.includes(current.gpu_chip)
    ? current.gpu_chip
    : defaultGpuForCpu(current.brand, nextCpu, validGpus);

  return {
    cpu_tier: nextCpu,
    cpu_gen: nextGen,
    gpu_chip: nextGpu,
  };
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
