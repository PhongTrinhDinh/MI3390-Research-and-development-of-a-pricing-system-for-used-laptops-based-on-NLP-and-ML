import { describe, expect, it } from "vitest";
import {
  DEFAULT_FORM_STATE,
  FALLBACK_TAXONOMY,
  QUICK_PRESETS,
} from "@/constants/presets";
import {
  buildPredictionPayload,
  buildSpecChips,
  evaluateFormWarnings,
  getCpuGenBounds,
  getCpuOptions,
  getFlatGpuOptions,
  getRamOptions,
  getSeriesOptions,
  isHddSupported,
  isTouchSupported,
  reconcileBrandChange,
  reconcileCpuChange,
  resolveCpuGenState,
} from "@/utils/cascading";

describe("Hardware Compatibility & Cascading Rules", () => {
  it("filters series to brand and maps empty-series brands like Masstel to null", () => {
    const appleSeries = getSeriesOptions(FALLBACK_TAXONOMY, "Apple");
    expect(appleSeries.map((s) => s.value)).toEqual([
      "MacBook Air",
      "MacBook Pro",
      "MacBook Neo",
      null,
    ]);

    const masstelReconciled = reconcileBrandChange(
      FALLBACK_TAXONOMY,
      {
        brand: "Apple",
        series: "MacBook Pro",
        cpu_tier: "Apple M3",
        cpu_gen: 3,
        gpu_chip: "Apple Silicon GPU",
      },
      "Masstel",
    );
    expect(masstelReconciled.series).toBeNull();
    expect(masstelReconciled.cpu_tier.startsWith("Apple")).toBe(false);
    expect(masstelReconciled.gpu_chip).not.toBe("Apple Silicon GPU");
  });

  it("enforces Apple <-> CPU and Apple <-> GPU exclusivity", () => {
    const appleCpus = getCpuOptions(FALLBACK_TAXONOMY, "Apple").map(
      (c) => c.name,
    );
    expect(appleCpus).toContain("Apple M3 Pro");
    expect(appleCpus).toContain("Core i7");
    expect(appleCpus.some((c) => c.includes("Ryzen"))).toBe(false);
    expect(appleCpus.some((c) => c.includes("Snapdragon"))).toBe(false);
    expect(appleCpus.some((c) => c.includes("Ultra"))).toBe(false);

    // Apple Silicon locks GPU to Apple Silicon GPU
    expect(
      getFlatGpuOptions(FALLBACK_TAXONOMY, "Apple", "Apple M3 Pro"),
    ).toEqual(["Apple Silicon GPU"]);

    // Intel Mac allows only Intel integrated GPUs
    const intelMacGpus = getFlatGpuOptions(
      FALLBACK_TAXONOMY,
      "Apple",
      "Core i7",
    );
    expect(intelMacGpus).toContain("Intel Iris Xe Graphics");
    expect(intelMacGpus.some((g) => g.includes("RTX"))).toBe(false);

    // Non-Apple hides Apple CPUs and Apple Silicon GPU
    const dellCpus = getCpuOptions(FALLBACK_TAXONOMY, "Dell").map(
      (c) => c.name,
    );
    expect(dellCpus.some((c) => c.startsWith("Apple"))).toBe(false);
    const dellGpus = getFlatGpuOptions(FALLBACK_TAXONOMY, "Dell", "Core i5");
    expect(dellGpus).not.toContain("Apple Silicon GPU");
    expect(dellGpus).toContain("NVIDIA GeForce RTX 4060");
  });

  it("locks cpu_gen when locked_gen !== null and unlocks for Core i* and Ryzen 3/5/7/9", () => {
    const m3Gen = resolveCpuGenState(
      FALLBACK_TAXONOMY,
      "Apple M3 Pro",
      12,
      false,
    );
    expect(m3Gen.cpuGen).toBe(3);
    expect(m3Gen.isLocked).toBe(true);

    const a18Gen = resolveCpuGenState(
      FALLBACK_TAXONOMY,
      "Apple A18 Pro",
      12,
      false,
    );
    expect(a18Gen.cpuGen).toBe(1);
    expect(a18Gen.isLocked).toBe(true);

    const ultraGen = resolveCpuGenState(
      FALLBACK_TAXONOMY,
      "Core Ultra 7",
      12,
      false,
    );
    expect(ultraGen.cpuGen).toBe(14);
    expect(ultraGen.isLocked).toBe(true);

    const i5Gen = resolveCpuGenState(FALLBACK_TAXONOMY, "Core i5", 13, false);
    expect(i5Gen.cpuGen).toBe(13);
    expect(i5Gen.isLocked).toBe(false);

    const ryzenSwitch = reconcileCpuChange(
      FALLBACK_TAXONOMY,
      {
        brand: "ASUS",
        cpu_tier: "Core i5",
        cpu_gen: 13,
        gpu_chip: "Intel Iris Xe Graphics",
      },
      "Ryzen 5",
    );
    expect(ryzenSwitch.cpu_gen).toBe(5);

    const ryzenFromGen8 = reconcileCpuChange(
      FALLBACK_TAXONOMY,
      {
        brand: "ASUS",
        cpu_tier: "Core i5",
        cpu_gen: 8,
        gpu_chip: "Intel Iris Xe Graphics",
      },
      "Ryzen 5",
    );
    expect(ryzenFromGen8.cpu_gen).toBe(5);

    const sameVendorUnlockedSwitch = reconcileCpuChange(
      FALLBACK_TAXONOMY,
      {
        brand: "Lenovo",
        cpu_tier: "Core i5",
        cpu_gen: 4,
        gpu_chip: "Intel Graphics",
      },
      "Core i7",
    );
    expect(sameVendorUnlockedSwitch.cpu_gen).toBe(4);
  });

  it("preserves older Intel (Gen 1-5) and newer Ryzen (Gen 10+) generations in payload and chips", () => {
    const oldIntelForm = {
      ...DEFAULT_FORM_STATE,
      cpu_tier: "Core i5",
      cpu_gen: 4,
    };
    expect(
      buildPredictionPayload(oldIntelForm, FALLBACK_TAXONOMY).cpu_gen,
    ).toBe(4);
    expect(
      buildSpecChips(oldIntelForm, FALLBACK_TAXONOMY).primaryChips,
    ).toContain("Core i5 Gen 4");

    const newRyzenForm = {
      ...DEFAULT_FORM_STATE,
      brand: "ASUS",
      series: "TUF Gaming",
      cpu_tier: "Ryzen 5",
      cpu_gen: 10,
      gpu_chip: "AMD Radeon Graphics",
    };
    expect(
      buildPredictionPayload(newRyzenForm, FALLBACK_TAXONOMY).cpu_gen,
    ).toBe(10);
    expect(
      buildSpecChips(newRyzenForm, FALLBACK_TAXONOMY).primaryChips,
    ).toContain("Ryzen 5 Gen 10");
  });

  it("builds strict PredictionRequest payload without frontend-only askingPriceInput", () => {
    const payload = buildPredictionPayload(
      { ...DEFAULT_FORM_STATE, askingPriceInput: "15.5" },
      FALLBACK_TAXONOMY,
    );
    expect("askingPriceInput" in payload).toBe(false);
    expect("asking_price_million" in payload).toBe(false);
    expect(payload.touch_sensitive).toBe("no_touch");

    // Verify every Quick Preset stays valid through cascading helpers
    for (const preset of QUICK_PRESETS) {
      const validCpus = getCpuOptions(
        FALLBACK_TAXONOMY,
        preset.values.brand,
      ).map((c) => c.name);
      const validGpus = getFlatGpuOptions(
        FALLBACK_TAXONOMY,
        preset.values.brand,
        preset.values.cpu_tier,
      );
      expect(validCpus).toContain(preset.values.cpu_tier);
      expect(validGpus).toContain(preset.values.gpu_chip);
    }
  });

  it("filters integrated GPUs by CPU vendor, scopes 18/36GB RAM to Apple M3+, caps Intel Mac to Gen 10, and reconciles preset switches", () => {
    const intelGpus = getFlatGpuOptions(FALLBACK_TAXONOMY, "Lenovo", "Core i5");
    expect(intelGpus).not.toContain("AMD Radeon Graphics");
    expect(intelGpus).not.toContain("Qualcomm Adreno");
    expect(intelGpus).toContain("Intel Iris Xe Graphics");

    const amdGpus = getFlatGpuOptions(FALLBACK_TAXONOMY, "ASUS", "Ryzen 5");
    expect(amdGpus).toContain("AMD Radeon Graphics");
    expect(amdGpus).not.toContain("Intel Iris Xe Graphics");
    expect(amdGpus).not.toContain("Intel Arc Graphics");

    const qualcommGpus = getFlatGpuOptions(
      FALLBACK_TAXONOMY,
      "Dell",
      "Snapdragon X Elite",
    );
    expect(qualcommGpus).toEqual(["Qualcomm Adreno"]);

    expect(getRamOptions(FALLBACK_TAXONOMY, "Lenovo", "Core i5")).not.toContain(18);
    expect(getRamOptions(FALLBACK_TAXONOMY, "Apple", "Apple M3 Pro")).toContain(18);
    expect(isTouchSupported("Apple")).toBe(false);
    expect(isTouchSupported("Lenovo")).toBe(true);
    expect(isHddSupported(FALLBACK_TAXONOMY, "Apple M3 Pro")).toBe(false);
    expect(isHddSupported(FALLBACK_TAXONOMY, "Snapdragon X Elite")).toBe(false);
    expect(isHddSupported(FALLBACK_TAXONOMY, "Core i5")).toBe(true);

    const switchedFromMacPreset = reconcileBrandChange(
      FALLBACK_TAXONOMY,
      {
        ...DEFAULT_FORM_STATE,
        brand: "Apple",
        series: "MacBook Pro",
        cpu_tier: "Apple M3 Pro",
        cpu_gen: 3,
        gpu_chip: "Apple Silicon GPU",
        ram_gb: 18,
      },
      "Lenovo",
    );
    expect(switchedFromMacPreset.ram_gb).toBe(16);

    const switchedIntoApple = reconcileBrandChange(
      FALLBACK_TAXONOMY,
      {
        ...DEFAULT_FORM_STATE,
        brand: "Lenovo",
        series: "ThinkPad",
        cpu_tier: "Core i5",
        cpu_gen: 12,
        gpu_chip: "Intel Iris Xe Graphics",
        is_touch: true,
        hdd_gb: 500,
      },
      "Apple",
    );
    expect(switchedIntoApple.is_touch).toBe(false);
    expect(switchedIntoApple.hdd_gb).toBe(0);

    expect(getCpuGenBounds(FALLBACK_TAXONOMY, "Apple", "Core i7")).toEqual({
      min: 1,
      max: 10,
    });
    const intelMac = reconcileCpuChange(
      FALLBACK_TAXONOMY,
      {
        brand: "Apple",
        cpu_tier: "Apple M3",
        cpu_gen: 3,
        gpu_chip: "Apple Silicon GPU",
        ram_gb: 16,
        hdd_gb: 0,
      },
      "Core i7",
    );
    expect(intelMac.cpu_gen).toBe(10);
  });

  it("emits soft contradiction warnings for Like New + Repaired and Old CPU + Modern RTX", () => {
    const condWarnings = evaluateFormWarnings(
      { ...DEFAULT_FORM_STATE, is_like_new: true, is_repaired: true },
      FALLBACK_TAXONOMY,
    );
    expect(condWarnings.map((w) => w.code)).toContain("S1_LIKE_NEW_AND_REPAIRED");

    const eraWarnings = evaluateFormWarnings(
      {
        ...DEFAULT_FORM_STATE,
        brand: "ASUS",
        series: "TUF Gaming",
        cpu_tier: "Core i5",
        cpu_gen: 6,
        gpu_chip: "NVIDIA GeForce RTX 4060",
      },
      FALLBACK_TAXONOMY,
    );
    expect(eraWarnings.map((w) => w.code)).toContain("S2_OLD_CPU_MODERN_RTX");

    const airMismatch = evaluateFormWarnings(
      {
        ...DEFAULT_FORM_STATE,
        brand: "Apple",
        series: "MacBook Air",
        cpu_tier: "Apple M3 Pro",
        cpu_gen: 3,
        gpu_chip: "Apple Silicon GPU",
        ram_gb: 18,
      },
      FALLBACK_TAXONOMY,
    );
    expect(airMismatch.map((w) => w.code)).toContain("S5_SERIES_CHIP_TIER_MISMATCH");

    expect(evaluateFormWarnings(DEFAULT_FORM_STATE, FALLBACK_TAXONOMY)).toEqual([]);
  });
});
