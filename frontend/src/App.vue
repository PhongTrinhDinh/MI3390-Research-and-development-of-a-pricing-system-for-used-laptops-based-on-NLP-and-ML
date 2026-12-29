<script setup lang="ts">
import { nextTick, onMounted, ref } from "vue";
import HeaderBar from "@/components/HeaderBar.vue";
import QuickPresetsBar from "@/components/QuickPresetsBar.vue";
import SpecsForm from "@/components/SpecsForm.vue";
import ValuationResultCard from "@/components/ValuationResultCard.vue";
import { useValuation } from "@/composables/useValuation";

const {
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
} = useValuation();

const resultAnchor = ref<HTMLElement | null>(null);

onMounted(() => {
  void initApp();
});

async function handleSubmit() {
  const ok = await submitValuation();
  if (
    ok &&
    typeof window !== "undefined" &&
    window.innerWidth < 1024 &&
    resultAnchor.value &&
    typeof resultAnchor.value.scrollIntoView === "function"
  ) {
    await nextTick();
    resultAnchor.value.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}
</script>

<template>
  <div class="min-h-screen bg-slate-50 text-slate-900">
    <div class="mx-auto max-w-6xl space-y-4 px-4 py-5 sm:px-6 sm:py-7">
      <!-- Block 1: Header Bar + Live Health Badge -->
      <HeaderBar
        :health-state="healthState"
        :banner-message="healthBannerMessage"
        @retry="retryHealthCheck"
      />

      <!-- Block 2: Quick Presets Bar -->
      <QuickPresetsBar
        :active-preset-id="activePresetId"
        @select="applyPreset"
      />

      <!-- Blocks 3 & 4: Two-column Main Workspace -->
      <main
        class="grid grid-cols-1 items-start gap-5 lg:grid-cols-12 lg:gap-6"
      >
        <div class="lg:col-span-7">
          <SpecsForm
            :form="form"
            :taxonomy="taxonomy"
            :series-options="seriesOptions"
            :has-brand-series="hasBrandSeries"
            :cpu-groups="cpuGroups"
            :gpu-groups="gpuGroups"
            :ram-options="ramOptions"
            :cpu-gen-max="cpuGenBounds.max"
            :is-cpu-gen-locked="isCpuGenLocked"
            :is-gpu-locked="isGpuLocked"
            :is-touch-locked="isTouchLocked"
            :is-hdd-locked="isHddLocked"
            :form-warnings="formWarnings"
            :parsed-asking-price="parsedAskingPrice"
            :submit-error="submitError"
            :is-submitting="isSubmitting"
            :can-submit="canSubmit"
            @update-brand="selectBrand"
            @update-series="selectSeries"
            @update-cpu-tier="selectCpuTier"
            @update-cpu-gen="setCpuGen"
            @update-gpu="selectGpu"
            @update-ram="selectRam"
            @update-ssd="selectSsd"
            @update-screen-size="setScreenSize"
            @update-resolution="selectResolution"
            @toggle-condition="toggleCondition"
            @update-origin="selectOrigin"
            @update-region="selectRegion"
            @update-hdd="selectHdd"
            @update-asking-price="setAskingPriceInput"
            @submit="handleSubmit"
            @reset="resetForm"
          />
        </div>

        <div ref="resultAnchor" class="lg:col-span-5">
          <ValuationResultCard
            :snapshot="submittedSnapshot"
            :deal-assessment="submittedDealAssessment"
            :is-dirty-since-submit="isDirtySinceSubmit"
          />
        </div>
      </main>
    </div>
  </div>
</template>
