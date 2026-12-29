<script setup lang="ts">
import { Zap } from "lucide-vue-next";
import { QUICK_PRESETS } from "@/constants/presets";
import type { QuickPreset } from "@/types/api";

defineProps<{
  activePresetId: string | null;
}>();

const emit = defineEmits<{
  select: [preset: QuickPreset];
}>();
</script>

<template>
  <section
    aria-label="Cấu hình mẫu thử nhanh"
    class="rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-xs"
  >
    <div class="flex flex-col gap-2.5 lg:flex-row lg:items-center">
      <div
        class="flex shrink-0 items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-600"
      >
        <Zap class="h-4 w-4 text-teal-700" aria-hidden="true" />
        <span>Mẫu thử nhanh:</span>
      </div>

      <div class="grid flex-1 grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
        <button
          v-for="preset in QUICK_PRESETS"
          :key="preset.id"
          type="button"
          :data-testid="`preset-${preset.id}`"
          :aria-pressed="activePresetId === preset.id"
          class="group flex cursor-pointer flex-col items-start rounded-lg border px-3 py-2 text-left transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700"
          :class="
            activePresetId === preset.id
              ? 'border-teal-700 bg-teal-50/80 text-teal-950 ring-1 ring-teal-700/30'
              : 'border-slate-200 bg-slate-50/70 text-slate-800 hover:border-teal-600/60 hover:bg-teal-50/40'
          "
          @click="emit('select', preset)"
        >
          <span class="text-xs font-bold leading-snug sm:text-sm">
            {{ preset.label }}
          </span>
          <span
            class="mt-0.5 text-[11px] font-medium tabular-nums"
            :class="
              activePresetId === preset.id
                ? 'text-teal-800'
                : 'text-slate-500 group-hover:text-slate-700'
            "
          >
            {{ preset.hint }}
          </span>
        </button>
      </div>
    </div>
  </section>
</template>
