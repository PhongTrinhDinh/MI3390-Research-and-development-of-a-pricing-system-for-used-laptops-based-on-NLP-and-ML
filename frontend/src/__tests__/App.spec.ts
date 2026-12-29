import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "@/App.vue";
import { FALLBACK_TAXONOMY } from "@/constants/presets";

function mockFetchHandlers(options: {
  healthStatus?: number;
  modelLoaded?: boolean;
  predictedSequence?: number[];
}) {
  const healthStatus = options.healthStatus ?? 200;
  const modelLoaded = options.modelLoaded ?? true;
  const seq = options.predictedSequence ?? [13_200_000, 14_600_000];
  let predIdx = 0;
  const submittedBodies: Array<Record<string, unknown>> = [];

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();

    if (url.endsWith("/health")) {
      return new Response(
        JSON.stringify({
          status: modelLoaded ? "ok" : "degraded",
          model_loaded: modelLoaded,
        }),
        { status: healthStatus, headers: { "Content-Type": "application/json" } },
      );
    }

    if (url.endsWith("/api/v1/taxonomy")) {
      return new Response(JSON.stringify(FALLBACK_TAXONOMY), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.endsWith("/api/v1/predictions")) {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as Record<
        string,
        unknown
      >;
      submittedBodies.push(parsed);
      const predicted = seq[Math.min(predIdx, seq.length - 1)] ?? 13_200_000;
      predIdx += 1;
      return new Response(
        JSON.stringify({
          predicted_price_vnd: predicted,
          fair_price_min_vnd: predicted - 1_800_000,
          fair_price_max_vnd: predicted + 1_900_000,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    return new Response(JSON.stringify({ detail: "Not Found" }), { status: 404 });
  });

  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, submittedBodies };
}

describe("App 4-Block Integration Flow", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders 503 degraded warning banner and disables submit while keeping presets interactive", async () => {
    mockFetchHandlers({ healthStatus: 503, modelLoaded: false });
    const wrapper = mount(App);
    await flushPromises();

    expect(wrapper.get("[data-testid='health-warning-banner']").text()).toContain(
      "503",
    );
    const submitBtn = wrapper.get("[data-testid='submit-btn']");
    expect((submitBtn.element as HTMLButtonElement).disabled).toBe(true);

    // Quick preset still populates form cleanly
    await wrapper.get("[data-testid='preset-macbook-pro-m3-pro']").trigger("click");
    const cpuGenInput = wrapper.get("#field-cpu-gen").element as HTMLInputElement;
    expect(cpuGenInput.disabled).toBe(true);
    expect(cpuGenInput.value).toBe("3");
  });

  it("completes full valuation, Deal Checker, second re-run price delta, and reset flow", async () => {
    const { submittedBodies } = mockFetchHandlers({
      healthStatus: 200,
      modelLoaded: true,
      predictedSequence: [13_200_000, 14_600_000],
    });

    const wrapper = mount(App);
    await flushPromises();

    expect(wrapper.get("[data-testid='health-badge']").text()).toContain(
      "Mô hình sẵn sàng",
    );
    expect(wrapper.find("[data-testid='empty-result-card']").exists()).toBe(
      true,
    );

    // Select ThinkPad preset (asking_price_million = 12.8)
    await wrapper.get("[data-testid='preset-lenovo-thinkpad-i5']").trigger("click");
    expect(wrapper.get("[data-testid='asking-price-preview']").text()).toContain(
      "12.800.000 ₫",
    );

    // Open collapsible drawer and toggle has_warranty
    const drawerBtn = wrapper.get("[data-testid='condition-drawer-toggle']");
    expect(drawerBtn.attributes("aria-expanded")).toBe("false");
    await drawerBtn.trigger("click");
    expect(drawerBtn.attributes("aria-expanded")).toBe("true");
    await wrapper.get("[data-testid='toggle-has_warranty']").trigger("click");

    // Submit first valuation
    await wrapper.get("form").trigger("submit.prevent");
    await flushPromises();

    expect(submittedBodies).toHaveLength(1);
    expect(submittedBodies[0]?.has_warranty).toBe(true);
    expect("asking_price_million" in (submittedBodies[0] ?? {})).toBe(false);

    expect(wrapper.get("[data-testid='recommended-price']").text()).toBe(
      "13.200.000 ₫",
    );
    expect(wrapper.find("[data-testid='price-delta-badge']").exists()).toBe(
      false,
    );
    expect(wrapper.get("[data-testid='deal-checker-box']").text()).toContain(
      "Giá hợp lý",
    );

    // Tweak RAM to 32 GB -> dirty badge appears -> re-submit shows +1.4tr vs lần trước
    await wrapper.get("#field-ram").setValue("32");
    expect(wrapper.find("[data-testid='dirty-specs-badge']").exists()).toBe(
      true,
    );

    await wrapper.get("form").trigger("submit.prevent");
    await flushPromises();

    expect(wrapper.get("[data-testid='recommended-price']").text()).toBe(
      "14.600.000 ₫",
    );
    expect(wrapper.get("[data-testid='price-delta-badge']").text()).toBe(
      "+1.4tr vs lần trước",
    );

    // Reset restores Empty State
    await wrapper.get("[data-testid='reset-btn']").trigger("click");
    expect(wrapper.find("[data-testid='empty-result-card']").exists()).toBe(
      true,
    );
  });

  it("submits Gen 4 Intel CPUs accurately and syncs #field-cpu-gen DOM value on out-of-range or empty input", async () => {
    const { submittedBodies } = mockFetchHandlers({
      healthStatus: 200,
      modelLoaded: true,
    });

    const wrapper = mount(App);
    await flushPromises();

    const genInput = wrapper.get("#field-cpu-gen");
    const el = genInput.element as HTMLInputElement;

    // 1. Entering Gen 4 on Core i5 keeps "4" in DOM and posts cpu_gen: 4
    el.value = "4";
    await genInput.trigger("change");
    expect(el.value).toBe("4");
    await wrapper.get("form").trigger("submit.prevent");
    await flushPromises();
    expect(submittedBodies[0]?.cpu_gen).toBe(4);
    expect(wrapper.get("[data-testid='spec-summary-chips']").text()).toContain(
      "Core i5 Gen 4",
    );

    // 2. Typing out-of-range "25" when state is already 16 resets DOM input.value back to "16"
    el.value = "16";
    await genInput.trigger("change");
    expect(el.value).toBe("16");
    el.value = "25";
    await genInput.trigger("change");
    expect(el.value).toBe("16");

    // 3. Clearing "" when state is already 12 resets DOM input.value back to "12"
    el.value = "12";
    await genInput.trigger("change");
    expect(el.value).toBe("12");
    el.value = "";
    await genInput.trigger("change");
    expect(el.value).toBe("12");
  });

  it("shows amber soft-contradiction warning banner when Like New and Repaired are both enabled", async () => {
    mockFetchHandlers({ healthStatus: 200, modelLoaded: true });
    const wrapper = mount(App);
    await flushPromises();

    expect(wrapper.find("[data-testid='soft-contradiction-warnings']").exists()).toBe(false);

    await wrapper.get("[data-testid='condition-drawer-toggle']").trigger("click");
    await wrapper.get("[data-testid='toggle-is_like_new']").trigger("click");
    await wrapper.get("[data-testid='toggle-is_repaired']").trigger("click");

    const warningBanner = wrapper.get("[data-testid='soft-contradiction-warnings']");
    expect(warningBanner.text()).toContain("Like New");
    expect(warningBanner.text()).toContain("Đã sửa chữa");
    // Soft warnings are advisory only; submit remains enabled
    expect((wrapper.get("[data-testid='submit-btn']").element as HTMLButtonElement).disabled).toBe(false);
  });
});
