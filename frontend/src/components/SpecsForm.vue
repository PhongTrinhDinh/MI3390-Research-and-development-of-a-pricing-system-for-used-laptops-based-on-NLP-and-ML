<script setup lang="ts">
import {
  AlertCircle,
  AlertTriangle,
  Calculator,
  Check,
  ChevronDown,
  Loader2,
  Lock,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-vue-next";
import { computed, ref } from "vue";
import {
  CONDITION_TOGGLES,
  NULL_SERIES_SENTINEL,
  ORIGIN_OPTIONS,
  REGION_OPTIONS,
} from "@/constants/presets";
import type {
  ConditionToggleKey,
  HddCapacityGb,
  NormalizedApiError,
  OriginType,
  RegionGroup,
  TaxonomyResponse,
  ValuationFormState,
} from "@/types/api";
import type {
  CpuOptionGroup,
  GpuOptionGroup,
  SeriesSelectOption,
  SoftWarningItem,
} from "@/utils/cascading";
import {
  formatStorageGb,
  formatVnd,
  type ParsedAskingPrice,
} from "@/utils/formatters";

const props = defineProps<{
  form: ValuationFormState;
  taxonomy: TaxonomyResponse;
  seriesOptions: SeriesSelectOption[];
  hasBrandSeries: boolean;
  cpuGroups: CpuOptionGroup[];
  gpuGroups: GpuOptionGroup[];
  ramOptions: number[];
  cpuGenMax: number;
  isCpuGenLocked: boolean;
  isGpuLocked: boolean;
  isTouchLocked: boolean;
  isHddLocked: boolean;
  formWarnings: SoftWarningItem[];
  parsedAskingPrice: ParsedAskingPrice;
  submitError: NormalizedApiError | null;
  isSubmitting: boolean;
  canSubmit: boolean;
}>();

const emit = defineEmits<{
  updateBrand: [brand: string];
  updateSeries: [series: string | null];
  updateCpuTier: [cpuTier: string];
  updateCpuGen: [cpuGen: number];
  updateGpu: [gpu: string];
  updateRam: [ramGb: number];
  updateSsd: [ssdGb: number];
  updateScreenSize: [screenInch: number];
  updateResolution: [resolution: string];
  toggleCondition: [key: ConditionToggleKey];
  updateOrigin: [origin: OriginType];
  updateRegion: [region: RegionGroup];
  updateHdd: [hddGb: HddCapacityGb];
  updateAskingPrice: [raw: string];
  submit: [];
  reset: [];
}>();

const isDrawerOpen = ref(false);

const selectedSeriesValue = computed(() =>
  props.form.series === null ? NULL_SERIES_SENTINEL : props.form.series,
);

const drawerSummary = computed(() => {
  const activeCount = CONDITION_TOGGLES.filter(
    (item) => props.form[item.key],
  ).length;
  const regionLabel =
    REGION_OPTIONS.find((r) => r.value === props.form.region_group)
      ?.shortLabel ?? "TP. HCM";
  const parts: string[] = [];
  if (activeCount > 0) {
    parts.push(`${activeCount} tình trạng đã chọn`);
  }
  parts.push(regionLabel);
  if (props.form.hdd_gb > 0) {
    parts.push(`+HDD ${props.form.hdd_gb}GB`);
  }
  return parts.join(" · ");
});

const askingDescribedBy = computed(() =>
  props.parsedAskingPrice.error
    ? "asking-price-error asking-price-preview"
    : "asking-price-preview",
);

function onSeriesSelect(event: Event) {
  const val = (event.target as HTMLSelectElement).value;
  emit("updateSeries", val === NULL_SERIES_SENTINEL ? null : val);
}

function onCpuGenInput(event: Event) {
  const input = event.target as HTMLInputElement;
  const trimmed = input.value.trim();
  const parsed = trimmed === "" ? Number.NaN : Number(trimmed);
  emit("updateCpuGen", parsed);
  input.value = String(props.form.cpu_gen);
}

function onScreenInput(event: Event) {
  const raw = Number((event.target as HTMLInputElement).value);
  if (Number.isFinite(raw)) {
    emit("updateScreenSize", raw);
  }
}
</script>

<template>
  <form
    class="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    novalidate
    @submit.prevent="emit('submit')"
  >
    <div class="mb-4 flex items-center justify-between border-b border-slate-100 pb-3">
      <h2 class="text-base font-bold text-slate-900">1. Cấu hình cốt lõi</h2>
      <span class="text-xs font-medium text-slate-500">
        Taxonomy v{{ taxonomy.taxonomy_version }}
      </span>
    </div>

    <!-- Core Hardware Grid -->
    <div class="space-y-4">
      <!-- Brand & Series -->
      <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label
            for="field-brand"
            class="mb-1.5 block text-xs font-semibold text-slate-700"
          >
            Hãng sản xuất
          </label>
          <select
            id="field-brand"
            :value="form.brand"
            class="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
            @change="emit('updateBrand', ($event.target as HTMLSelectElement).value)"
          >
            <option
              v-for="brand in taxonomy.brands"
              :key="brand"
              :value="brand"
            >
              {{ brand }}
            </option>
          </select>
        </div>

        <div>
          <div class="mb-1.5 flex items-center justify-between">
            <label
              for="field-series"
              class="block text-xs font-semibold text-slate-700"
            >
              Dòng máy
            </label>
            <span
              v-if="!hasBrandSeries"
              class="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500"
            >
              <Lock class="h-3 w-3" aria-hidden="true" />
              Không phân dòng
            </span>
          </div>
          <select
            id="field-series"
            :value="selectedSeriesValue"
            :disabled="!hasBrandSeries"
            class="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20 disabled:cursor-not-allowed disabled:bg-slate-100 disabled:text-slate-500"
            @change="onSeriesSelect"
          >
            <option
              v-for="opt in seriesOptions"
              :key="opt.value ?? NULL_SERIES_SENTINEL"
              :value="opt.value ?? NULL_SERIES_SENTINEL"
            >
              {{ opt.label }}
            </option>
          </select>
        </div>
      </div>

      <!-- CPU Tier & CPU Gen -->
      <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label
            for="field-cpu-tier"
            class="mb-1.5 block text-xs font-semibold text-slate-700"
          >
            Dòng CPU
          </label>
          <select
            id="field-cpu-tier"
            :value="form.cpu_tier"
            class="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
            @change="emit('updateCpuTier', ($event.target as HTMLSelectElement).value)"
          >
            <optgroup
              v-for="group in cpuGroups"
              :key="group.brand"
              :label="group.brand"
            >
              <option
                v-for="cpu in group.options"
                :key="cpu.name"
                :value="cpu.name"
              >
                {{ cpu.name }}
              </option>
            </optgroup>
          </select>
        </div>

        <div>
          <div class="mb-1.5 flex items-center justify-between">
            <label
              for="field-cpu-gen"
              class="block text-xs font-semibold text-slate-700"
            >
              Thế hệ (Gen)
            </label>
            <span
              v-if="isCpuGenLocked"
              data-testid="cpu-gen-lock-badge"
              class="inline-flex items-center gap-1 rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-600"
            >
              <Lock class="h-3 w-3" aria-hidden="true" />
              Cố định theo chip
            </span>
            <span v-else class="text-[11px] font-medium text-slate-500">
              1 – {{ cpuGenMax }}
            </span>
          </div>
          <input
            id="field-cpu-gen"
            type="number"
            min="1"
            :max="cpuGenMax"
            step="1"
            :value="form.cpu_gen"
            :disabled="isCpuGenLocked"
            class="tabular-nums w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20 disabled:cursor-not-allowed disabled:bg-slate-100 disabled:text-slate-500"
            @change="onCpuGenInput"
          />
        </div>
      </div>

      <!-- GPU -->
      <div>
        <div class="mb-1.5 flex items-center justify-between">
          <label
            for="field-gpu"
            class="block text-xs font-semibold text-slate-700"
          >
            Card đồ họa (GPU)
          </label>
          <span
            v-if="isGpuLocked"
            class="inline-flex items-center gap-1 rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-600"
          >
            <Lock class="h-3 w-3" aria-hidden="true" />
            Tích hợp Apple Silicon
          </span>
        </div>
        <select
          id="field-gpu"
          :value="form.gpu_chip"
          :disabled="isGpuLocked"
          class="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20 disabled:cursor-not-allowed disabled:bg-slate-100 disabled:text-slate-500"
          @change="emit('updateGpu', ($event.target as HTMLSelectElement).value)"
        >
          <optgroup
            v-for="group in gpuGroups"
            :key="group.label"
            :label="group.label"
          >
            <option v-for="gpu in group.options" :key="gpu" :value="gpu">
              {{ gpu }}
            </option>
          </optgroup>
        </select>
      </div>

      <!-- RAM & SSD -->
      <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label
            for="field-ram"
            class="mb-1.5 block text-xs font-semibold text-slate-700"
          >
            RAM
          </label>
          <select
            id="field-ram"
            :value="form.ram_gb"
            class="tabular-nums w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
            @change="emit('updateRam', Number(($event.target as HTMLSelectElement).value))"
          >
            <option
              v-for="gb in ramOptions"
              :key="gb"
              :value="gb"
            >
              {{ gb }} GB
            </option>
          </select>
        </div>

        <div>
          <label
            for="field-ssd"
            class="mb-1.5 block text-xs font-semibold text-slate-700"
          >
            Ổ cứng SSD
          </label>
          <select
            id="field-ssd"
            :value="form.ssd_gb"
            class="tabular-nums w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
            @change="emit('updateSsd', Number(($event.target as HTMLSelectElement).value))"
          >
            <option
              v-for="gb in taxonomy.ssd_options_gb"
              :key="gb"
              :value="gb"
            >
              {{ formatStorageGb(gb) }}
            </option>
          </select>
        </div>
      </div>

      <!-- Screen Size Slider & Resolution -->
      <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <div class="mb-1.5 flex items-center justify-between">
            <label
              for="field-screen"
              class="block text-xs font-semibold text-slate-700"
            >
              Màn hình
            </label>
            <span
              data-testid="screen-size-readout"
              class="tabular-nums rounded bg-teal-50 px-2 py-0.5 text-xs font-bold text-teal-800"
            >
              {{ form.screen_size_inch.toFixed(1) }}"
            </span>
          </div>
          <div class="pt-1.5">
            <input
              id="field-screen"
              type="range"
              min="10.0"
              max="18.5"
              step="0.1"
              :value="form.screen_size_inch"
              class="spec-slider w-full"
              @input="onScreenInput"
            />
            <div
              class="tabular-nums mt-1.5 flex justify-between text-[11px] font-medium text-slate-400"
              aria-hidden="true"
            >
              <span>10.0"</span>
              <span>13.3"</span>
              <span>15.6"</span>
              <span>18.5"</span>
            </div>
          </div>
        </div>

        <div>
          <label
            for="field-resolution"
            class="mb-1.5 block text-xs font-semibold text-slate-700"
          >
            Độ phân giải
          </label>
          <select
            id="field-resolution"
            :value="form.resolution"
            class="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 transition-colors focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
            @change="emit('updateResolution', ($event.target as HTMLSelectElement).value)"
          >
            <option
              v-for="res in taxonomy.resolutions"
              :key="res.name"
              :value="res.name"
            >
              {{ res.name }} ({{ res.pixels }})
            </option>
          </select>
        </div>
      </div>
    </div>

    <!-- Collapsible Condition & Region Drawer -->
    <div class="mt-5 rounded-xl border border-slate-200 bg-slate-50/70">
      <button
        id="condition-drawer-toggle"
        type="button"
        data-testid="condition-drawer-toggle"
        :aria-expanded="isDrawerOpen"
        aria-controls="condition-drawer-panel"
        class="flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl px-4 py-3 text-left transition-colors hover:bg-slate-100/80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700"
        @click="isDrawerOpen = !isDrawerOpen"
      >
        <span class="flex items-center gap-2 text-xs font-bold text-slate-800 sm:text-sm">
          <SlidersHorizontal class="h-4 w-4 text-teal-700" aria-hidden="true" />
          <span>Tình trạng &amp; Khu vực</span>
        </span>
        <span class="flex items-center gap-2">
          <span
            class="hidden rounded-full bg-white px-2.5 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-slate-200 sm:inline-block"
          >
            {{ drawerSummary }}
          </span>
          <ChevronDown
            class="h-4 w-4 text-slate-500 transition-transform duration-150"
            :class="{ 'rotate-180': isDrawerOpen }"
            aria-hidden="true"
          />
        </span>
      </button>

      <div
        v-show="isDrawerOpen"
        id="condition-drawer-panel"
        data-testid="condition-drawer-panel"
        role="region"
        aria-labelledby="condition-drawer-toggle"
        class="space-y-4 border-t border-slate-200 px-4 py-4"
      >
        <!-- 5 Condition Toggle Pills -->
        <div>
          <span class="mb-2 block text-xs font-semibold text-slate-700">
            Tình trạng thực tế &amp; Tính năng thêm
          </span>
          <div class="flex flex-wrap gap-2">
            <button
              v-for="item in CONDITION_TOGGLES"
              :key="item.key"
              type="button"
              :data-testid="`toggle-${item.key}`"
              :aria-pressed="form[item.key]"
              :disabled="item.key === 'is_touch' && isTouchLocked"
              class="inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 disabled:cursor-not-allowed disabled:border-slate-200 disabled:bg-slate-100 disabled:text-slate-400"
              :class="
                form[item.key]
                  ? item.isNegative
                    ? 'border-amber-600 bg-amber-50 text-amber-900'
                    : 'border-teal-700 bg-teal-50 text-teal-900'
                  : 'border-slate-300 bg-white text-slate-700 hover:border-slate-400 hover:bg-slate-50'
              "
              @click="emit('toggleCondition', item.key)"
            >
              <Check
                v-if="form[item.key]"
                class="h-3.5 w-3.5"
                aria-hidden="true"
              />
              <span>{{ item.label }}</span>
            </button>
          </div>
        </div>

        <!-- Origin, Region & Extra HDD -->
        <div class="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <label
              for="field-origin"
              class="mb-1 block text-xs font-semibold text-slate-700"
            >
              Nguồn gốc
            </label>
            <select
              id="field-origin"
              :value="form.origin_type"
              class="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20 sm:text-sm"
              @change="
                emit(
                  'updateOrigin',
                  ($event.target as HTMLSelectElement).value as OriginType,
                )
              "
            >
              <option
                v-for="opt in ORIGIN_OPTIONS"
                :key="opt.value"
                :value="opt.value"
              >
                {{ opt.label }}
              </option>
            </select>
          </div>

          <div>
            <label
              for="field-region"
              class="mb-1 block text-xs font-semibold text-slate-700"
            >
              Khu vực
            </label>
            <select
              id="field-region"
              :value="form.region_group"
              class="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20 sm:text-sm"
              @change="
                emit(
                  'updateRegion',
                  ($event.target as HTMLSelectElement).value as RegionGroup,
                )
              "
            >
              <option
                v-for="opt in REGION_OPTIONS"
                :key="opt.value"
                :value="opt.value"
              >
                {{ opt.label }}
              </option>
            </select>
          </div>

          <div>
            <label
              for="field-hdd"
              class="mb-1 block text-xs font-semibold text-slate-700"
            >
              Ổ cứng phụ HDD
            </label>
            <select
              id="field-hdd"
              :value="form.hdd_gb"
              :disabled="isHddLocked"
              class="tabular-nums w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20 disabled:cursor-not-allowed disabled:bg-slate-100 disabled:text-slate-500 sm:text-sm"
              @change="
                emit(
                  'updateHdd',
                  Number(
                    ($event.target as HTMLSelectElement).value,
                  ) as HddCapacityGb,
                )
              "
            >
              <option
                v-for="gb in taxonomy.hdd_options_gb"
                :key="gb"
                :value="gb"
              >
                {{ formatStorageGb(gb, true) }}
              </option>
            </select>
          </div>
        </div>
      </div>
    </div>

    <!-- Asking Price + Live VND Preview -->
    <div class="mt-5 border-t border-slate-100 pt-4">
      <div class="mb-1.5 flex flex-wrap items-baseline justify-between gap-2">
        <label
          for="field-asking-price"
          class="block text-xs font-semibold text-slate-800 sm:text-sm"
        >
          Giá đang rao
          <span class="font-normal text-slate-500">(Triệu VNĐ, tùy chọn)</span>
        </label>
        <span
          id="asking-price-preview"
          data-testid="asking-price-preview"
          class="tabular-nums text-xs font-semibold"
          :class="
            parsedAskingPrice.vnd !== null
              ? 'text-teal-800'
              : 'text-slate-500'
          "
        >
          <template v-if="parsedAskingPrice.vnd !== null">
            = {{ formatVnd(parsedAskingPrice.vnd) }}
          </template>
          <template v-else>
            Nhập để bật kiểm tra độ hời (Deal Checker)
          </template>
        </span>
      </div>

      <div class="relative">
        <input
          id="field-asking-price"
          data-testid="asking-price-input"
          type="text"
          inputmode="decimal"
          autocomplete="off"
          :value="form.askingPriceInput"
          :aria-invalid="Boolean(parsedAskingPrice.error)"
          :aria-describedby="askingDescribedBy"
          placeholder="Ví dụ: 12.8 (tương đương 12.800.000 ₫)"
          class="tabular-nums w-full rounded-lg border bg-white py-2.5 pr-20 pl-3.5 text-sm font-medium text-slate-900 transition-colors focus:outline-none focus:ring-2"
          :class="
            parsedAskingPrice.error
              ? 'border-rose-500 focus:border-rose-600 focus:ring-rose-500/20'
              : 'border-slate-300 focus:border-teal-700 focus:ring-teal-700/20'
          "
          @input="
            emit('updateAskingPrice', ($event.target as HTMLInputElement).value)
          "
        />
        <span
          class="pointer-events-none absolute inset-y-0 right-3 flex items-center text-xs font-semibold text-slate-500"
          aria-hidden="true"
        >
          Triệu ₫
        </span>
      </div>

      <p
        v-if="parsedAskingPrice.error"
        id="asking-price-error"
        data-testid="asking-price-error"
        role="alert"
        class="mt-1.5 flex items-center gap-1.5 text-xs font-medium text-rose-700"
      >
        <AlertCircle class="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span>{{ parsedAskingPrice.error }}</span>
      </p>
    </div>

    <!-- Soft Contradiction Warnings (Advisory Only) -->
    <div
      v-if="formWarnings.length > 0"
      data-testid="soft-contradiction-warnings"
      role="status"
      aria-live="polite"
      class="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950 sm:text-sm"
    >
      <AlertTriangle class="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
      <ul class="space-y-1">
        <li v-for="warning in formWarnings" :key="warning.code" class="font-medium">
          {{ warning.message }}
        </li>
      </ul>
    </div>

    <!-- Submission API Error Banner -->
    <div
      v-if="submitError"
      data-testid="submit-error-alert"
      role="alert"
      class="mt-4 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-900 sm:text-sm"
    >
      <AlertCircle class="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
      <span>{{ submitError.message }}</span>
    </div>

    <!-- Primary & Reset Actions -->
    <div class="mt-5 flex flex-col gap-2.5 sm:flex-row">
      <button
        type="submit"
        data-testid="submit-btn"
        :disabled="!canSubmit"
        class="inline-flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-lg bg-teal-700 px-5 py-2.5 text-sm font-bold text-white shadow-xs transition-colors duration-150 hover:bg-teal-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-500"
      >
        <Loader2
          v-if="isSubmitting"
          class="h-4 w-4 animate-spin"
          aria-hidden="true"
        />
        <Calculator v-else class="h-4 w-4" aria-hidden="true" />
        <span>{{ isSubmitting ? "Đang định giá..." : "Định giá ngay" }}</span>
      </button>

      <button
        type="button"
        data-testid="reset-btn"
        class="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition-colors duration-150 hover:bg-slate-50 hover:text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700"
        @click="emit('reset')"
      >
        <RotateCcw class="h-4 w-4" aria-hidden="true" />
        <span>Đặt lại</span>
      </button>
    </div>
  </form>
</template>
