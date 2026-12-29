<script setup lang="ts">
import {
  AlertCircle,
  BadgeCheck,
  Laptop,
  Minus,
  Scale,
  Tag,
  TrendingDown,
  TrendingUp,
} from "lucide-vue-next";
import { computed } from "vue";
import type {
  DealAssessment,
  SubmittedValuationSnapshot,
} from "@/types/api";
import { computeGaugeGeometry } from "@/utils/dealChecker";
import { formatPriceDelta, formatVnd } from "@/utils/formatters";

const props = defineProps<{
  snapshot: SubmittedValuationSnapshot | null;
  dealAssessment: DealAssessment | null;
  isDirtySinceSubmit: boolean;
}>();

const priceDelta = computed(() => {
  const snap = props.snapshot;
  if (!snap || snap.previousPredictedVnd === null) {
    return null;
  }
  return formatPriceDelta(
    snap.response.predicted_price_vnd,
    snap.previousPredictedVnd,
  );
});

const gauge = computed(() => {
  const snap = props.snapshot;
  if (!snap) {
    return null;
  }
  return computeGaugeGeometry(
    snap.response.fair_price_min_vnd,
    snap.response.predicted_price_vnd,
    snap.response.fair_price_max_vnd,
    props.dealAssessment?.askVnd ?? null,
  );
});

const dealStyles = computed(() => {
  const tone = props.dealAssessment?.tone;
  if (tone === "good") {
    return {
      box: "border-emerald-200 bg-emerald-50 text-emerald-950",
      pill: "bg-emerald-100 text-emerald-900",
      pin: "bg-emerald-600",
      icon: BadgeCheck,
    };
  }
  if (tone === "high") {
    return {
      box: "border-rose-200 bg-rose-50 text-rose-950",
      pill: "bg-rose-100 text-rose-900",
      pin: "bg-rose-600",
      icon: AlertCircle,
    };
  }
  return {
    box: "border-teal-200 bg-teal-50 text-teal-950",
    pill: "bg-teal-100 text-teal-900",
    pin: "bg-amber-600",
    icon: Scale,
  };
});
</script>

<template>
  <section
    aria-labelledby="valuation-result-heading"
    aria-live="polite"
    class="lg:sticky lg:top-6"
  >
    <!-- Empty State (before first submit or after reset) -->
    <div
      v-if="!snapshot"
      data-testid="empty-result-card"
      class="flex min-h-[480px] flex-col justify-between rounded-xl border border-dashed border-slate-300 bg-white p-6 shadow-xs"
    >
      <div class="flex items-center justify-between border-b border-slate-100 pb-3">
        <h2
          id="valuation-result-heading"
          class="text-base font-bold text-slate-900"
        >
          2. Kết quả định giá
        </h2>
        <span
          class="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600"
        >
          Chờ thông số
        </span>
      </div>

      <div class="my-auto py-6 text-center">
        <div
          class="mx-auto mb-3.5 flex h-12 w-12 items-center justify-center rounded-xl bg-teal-50 text-teal-700 ring-1 ring-teal-200/70"
          aria-hidden="true"
        >
          <Laptop class="h-6 w-6" />
        </div>
        <h3 class="text-base font-bold text-slate-900">
          Sẵn sàng thẩm định cấu hình laptop
        </h3>
        <p class="mx-auto mt-1.5 max-w-sm text-xs leading-relaxed text-slate-600 sm:text-sm">
          Mô hình CatBoost ước lượng mức giá công bằng dựa trên dữ liệu giao
          dịch thị trường laptop cũ tại Việt Nam.
        </p>

        <ol
          class="mx-auto mt-5 max-w-md space-y-2.5 rounded-xl border border-slate-200 bg-slate-50/80 p-4 text-left text-xs text-slate-700 sm:text-sm"
        >
          <li class="flex items-start gap-2.5">
            <span
              class="tabular-nums flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-teal-700 text-[11px] font-bold text-white"
              aria-hidden="true"
            >
              1
            </span>
            <span>
              Chọn <strong>Mẫu thử nhanh</strong> ở thanh trên hoặc điền cấu
              hình phần cứng cốt lõi.
            </span>
          </li>
          <li class="flex items-start gap-2.5">
            <span
              class="tabular-nums flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-teal-700 text-[11px] font-bold text-white"
              aria-hidden="true"
            >
              2
            </span>
            <span>
              Nhập thêm <strong>Giá đang rao</strong> (tùy chọn) nếu muốn kiểm
              tra độ hời tin đăng.
            </span>
          </li>
          <li class="flex items-start gap-2.5">
            <span
              class="tabular-nums flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-teal-700 text-[11px] font-bold text-white"
              aria-hidden="true"
            >
              3
            </span>
            <span>
              Nhấn <strong>Định giá ngay</strong> để nhận giá đề xuất và biên độ
              giao dịch C2C.
            </span>
          </li>
        </ol>
      </div>

      <p class="text-center text-[11px] text-slate-400">
        Kết quả làm tròn đến hàng nghìn VNĐ theo chuẩn thị trường C2C.
      </p>
    </div>

    <!-- Active Result State -->
    <div
      v-else
      data-testid="active-result-card"
      class="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    >
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
        <h2
          id="valuation-result-heading"
          class="text-base font-bold text-slate-900"
        >
          2. Kết quả định giá
        </h2>
        <span
          v-if="isDirtySinceSubmit"
          data-testid="dirty-specs-badge"
          class="rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-900"
        >
          Cấu hình đã sửa · Nhấn Định giá ngay
        </span>
        <span
          v-else
          class="rounded-full bg-teal-50 px-2.5 py-0.5 text-[11px] font-semibold text-teal-800"
        >
          Đã thẩm định
        </span>
      </div>

      <!-- Spec Summary Chips -->
      <div class="space-y-1.5" data-testid="spec-summary-chips">
        <div class="flex flex-wrap gap-1.5">
          <span
            v-for="chip in snapshot.primaryChips"
            :key="chip"
            class="rounded-md bg-slate-100 px-2 py-1 text-xs font-semibold text-slate-800"
          >
            {{ chip }}
          </span>
        </div>
        <div
          v-if="snapshot.conditionChips.length > 0"
          class="flex flex-wrap gap-1.5"
        >
          <span
            v-for="cChip in snapshot.conditionChips"
            :key="cChip"
            class="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600"
          >
            {{ cChip }}
          </span>
        </div>
      </div>

      <!-- Recommended Price + Diff vs Previous Check -->
      <div class="rounded-xl border border-teal-100 bg-gradient-to-br from-teal-50/70 via-white to-slate-50 p-4">
        <div
          class="text-[11px] font-bold uppercase tracking-wider text-slate-500"
        >
          Giá đề xuất hợp lý
        </div>

        <div class="mt-1 flex flex-wrap items-baseline gap-2.5">
          <div
            data-testid="recommended-price"
            class="tabular-nums text-3xl font-extrabold tracking-tight text-teal-800 sm:text-4xl"
          >
            {{ formatVnd(snapshot.response.predicted_price_vnd) }}
          </div>

          <span
            v-if="priceDelta"
            data-testid="price-delta-badge"
            class="tabular-nums inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-bold"
            :class="
              priceDelta.direction === 'up'
                ? 'bg-emerald-100 text-emerald-800'
                : priceDelta.direction === 'down'
                  ? 'bg-amber-100 text-amber-900'
                  : 'bg-slate-200 text-slate-700'
            "
          >
            <TrendingUp
              v-if="priceDelta.direction === 'up'"
              class="h-3.5 w-3.5"
              aria-hidden="true"
            />
            <TrendingDown
              v-else-if="priceDelta.direction === 'down'"
              class="h-3.5 w-3.5"
              aria-hidden="true"
            />
            <Minus v-else class="h-3.5 w-3.5" aria-hidden="true" />
            <span>{{ priceDelta.text }}</span>
          </span>
        </div>
      </div>

      <!-- Fair Market Range Gauge -->
      <div v-if="gauge" class="space-y-2.5" data-testid="fair-range-gauge">
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span class="font-semibold text-slate-700">
            Biên độ giao dịch C2C hợp lý
          </span>
          <div class="flex items-center gap-3 text-[11px] font-medium text-slate-600">
            <span class="inline-flex items-center gap-1">
              <span
                class="inline-block h-2.5 w-2.5 rounded-full bg-teal-700"
                aria-hidden="true"
              />
              Đề xuất
            </span>
            <span
              v-if="dealAssessment && gauge.askingPct !== null"
              class="inline-flex items-center gap-1"
            >
              <span
                class="inline-block h-2.5 w-2.5 rotate-45 rounded-[2px]"
                :class="dealStyles.pin"
                aria-hidden="true"
              />
              Giá rao
            </span>
          </div>
        </div>

        <div class="relative py-2.5">
          <!-- Base Track -->
          <div class="relative h-3 w-full rounded-full bg-slate-200/90">
            <!-- Highlighted Fair Range Band -->
            <div
              class="absolute inset-y-0 rounded-full border border-teal-500/40 bg-teal-200/80"
              :style="{
                left: `${gauge.fairLeftPct}%`,
                width: `${gauge.fairWidthPct}%`,
              }"
            />

            <!-- Recommended Price Marker Pin (●) -->
            <div
              data-testid="gauge-predicted-pin"
              :title="`Giá đề xuất: ${formatVnd(snapshot.response.predicted_price_vnd)}`"
              class="absolute top-1/2 z-10 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-teal-800 shadow-sm"
              :style="{ left: `${gauge.predictedPct}%` }"
            />

            <!-- Asking Price Marker Pin (▲ / diamond) -->
            <div
              v-if="dealAssessment && gauge.askingPct !== null"
              data-testid="gauge-asking-pin"
              :title="`Giá đang rao: ${formatVnd(dealAssessment.askVnd)}`"
              class="absolute top-1/2 z-20 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rotate-45 rounded-[3px] border-2 border-white shadow-sm"
              :class="dealStyles.pin"
              :style="{ left: `${gauge.askingPct}%` }"
            />
          </div>
        </div>

        <div
          class="tabular-nums flex items-center justify-between text-xs font-semibold text-slate-600"
        >
          <span data-testid="fair-min-price">
            {{ formatVnd(snapshot.response.fair_price_min_vnd) }}
          </span>
          <span data-testid="fair-max-price">
            {{ formatVnd(snapshot.response.fair_price_max_vnd) }}
          </span>
        </div>
      </div>

      <!-- Deal Checker Verdict Box (only when Asking Price > 0) -->
      <div
        v-if="dealAssessment"
        data-testid="deal-checker-box"
        class="rounded-xl border p-4"
        :class="dealStyles.box"
      >
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-2 text-sm font-extrabold">
            <component
              :is="dealStyles.icon"
              class="h-4 w-4 shrink-0"
              aria-hidden="true"
            />
            <span>
              Deal Checker: {{ dealAssessment.verdict }}
              <span class="tabular-nums">({{ dealAssessment.diffPctFormatted }})</span>
            </span>
          </div>

          <span
            class="tabular-nums inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-bold"
            :class="dealStyles.pill"
          >
            <Tag class="h-3 w-3" aria-hidden="true" />
            <span>{{ formatVnd(dealAssessment.askVnd) }}</span>
          </span>
        </div>

        <p class="mt-1.5 text-xs leading-relaxed opacity-90 sm:text-sm">
          {{ dealAssessment.advice }}
        </p>
      </div>
    </div>
  </section>
</template>
