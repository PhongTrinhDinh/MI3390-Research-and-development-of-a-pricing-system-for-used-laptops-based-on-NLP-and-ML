<script setup lang="ts">
import { AlertTriangle, Laptop, RefreshCw } from "lucide-vue-next";
import { computed } from "vue";
import type { ServiceHealthState } from "@/types/api";

const props = defineProps<{
  healthState: ServiceHealthState;
  bannerMessage: string | null;
}>();

const emit = defineEmits<{
  retry: [];
}>();

const statusBadge = computed(() => {
  switch (props.healthState) {
    case "ready":
      return {
        label: "Mô hình sẵn sàng",
        wrapperClass:
          "bg-emerald-50 text-emerald-800 border-emerald-200",
        dotClass: "bg-emerald-500",
      };
    case "checking":
      return {
        label: "Đang kiểm tra...",
        wrapperClass: "bg-slate-100 text-slate-700 border-slate-200",
        dotClass: "bg-slate-400 animate-pulse",
      };
    case "degraded":
      return {
        label: "Tạm ngưng (503)",
        wrapperClass: "bg-amber-50 text-amber-900 border-amber-300",
        dotClass: "bg-amber-500",
      };
    case "offline":
      return {
        label: "Mất kết nối",
        wrapperClass: "bg-rose-50 text-rose-800 border-rose-200",
        dotClass: "bg-rose-500",
      };
  }
});
</script>

<template>
  <header class="space-y-3">
    <div
      class="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-xs sm:flex-row sm:items-center sm:justify-between"
    >
      <div class="flex items-start gap-3.5 sm:items-center">
        <div
          class="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-teal-700 text-white shadow-xs"
          aria-hidden="true"
        >
          <Laptop class="h-5 w-5" />
        </div>
        <div>
          <h1
            class="text-lg font-bold tracking-tight text-slate-900 sm:text-xl"
          >
            Định Giá &amp; Thẩm Định Laptop Cũ
          </h1>
          <p class="mt-0.5 text-xs text-slate-600 sm:text-sm">
            Ước lượng mức giá giao dịch C2C hợp lý và kiểm tra độ hời tin đăng
            theo thời gian thực.
          </p>
        </div>
      </div>

      <div
        data-testid="health-badge"
        role="status"
        aria-live="polite"
        class="inline-flex items-center gap-2 self-start rounded-full border px-3 py-1.5 text-xs font-semibold sm:self-auto"
        :class="statusBadge.wrapperClass"
      >
        <span
          class="h-2 w-2 rounded-full"
          :class="statusBadge.dotClass"
          aria-hidden="true"
        />
        <span>{{ statusBadge.label }}</span>
      </div>
    </div>

    <div
      v-if="bannerMessage && (healthState === 'degraded' || healthState === 'offline')"
      data-testid="health-warning-banner"
      role="alert"
      class="flex flex-col gap-3 rounded-xl border px-4 py-3 text-sm sm:flex-row sm:items-center sm:justify-between"
      :class="
        healthState === 'degraded'
          ? 'border-amber-300 bg-amber-50 text-amber-950'
          : 'border-rose-200 bg-rose-50 text-rose-900'
      "
    >
      <div class="flex items-start gap-2.5">
        <AlertTriangle
          class="mt-0.5 h-4 w-4 shrink-0"
          :class="healthState === 'degraded' ? 'text-amber-700' : 'text-rose-700'"
          aria-hidden="true"
        />
        <span class="font-medium leading-relaxed">{{ bannerMessage }}</span>
      </div>
      <button
        type="button"
        data-testid="retry-health-btn"
        class="inline-flex shrink-0 cursor-pointer items-center gap-1.5 self-start rounded-lg border bg-white px-3 py-1.5 text-xs font-semibold transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 sm:self-auto"
        :class="
          healthState === 'degraded'
            ? 'border-amber-300 text-amber-900 hover:bg-amber-100'
            : 'border-rose-300 text-rose-900 hover:bg-rose-100'
        "
        @click="emit('retry')"
      >
        <RefreshCw class="h-3.5 w-3.5" aria-hidden="true" />
        <span>Thử lại</span>
      </button>
    </div>
  </header>
</template>
