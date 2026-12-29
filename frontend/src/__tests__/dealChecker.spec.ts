import { describe, expect, it } from "vitest";
import { computeGaugeGeometry, evaluateDeal } from "@/utils/dealChecker";
import {
  formatPriceDelta,
  formatVnd,
  parseAskingPriceInput,
} from "@/utils/formatters";

describe("VND Formatting, Asking Price Parser & Deal Checker", () => {
  it("formats integer VND and price deltas cleanly", () => {
    expect(formatVnd(13_200_000)).toBe("13.200.000 ₫");
    expect(formatPriceDelta(13_200_000, 11_800_000)).toEqual({
      text: "+1.4tr vs lần trước",
      direction: "up",
    });
    expect(formatPriceDelta(12_400_000, 13_000_000)).toEqual({
      text: "-600k vs lần trước",
      direction: "down",
    });
    expect(formatPriceDelta(13_000_000, 13_000_000)).toEqual({
      text: "Không đổi vs lần trước",
      direction: "same",
    });
  });

  it("parses optional asking price with comma/dot decimals and validates bounds", () => {
    expect(parseAskingPriceInput("")).toEqual({
      million: null,
      vnd: null,
      error: null,
    });
    expect(parseAskingPriceInput("0")).toEqual({
      million: null,
      vnd: null,
      error: null,
    });
    expect(parseAskingPriceInput("12.8")).toEqual({
      million: 12.8,
      vnd: 12_800_000,
      error: null,
    });
    expect(parseAskingPriceInput("15,5")).toEqual({
      million: 15.5,
      vnd: 15_500_000,
      error: null,
    });
    expect(parseAskingPriceInput("-3").error).toBeTruthy();
    expect(parseAskingPriceInput("650").error).toBeTruthy();
    expect(parseAskingPriceInput("abc").error).toBeTruthy();
  });

  it("computes Deal Checker verdicts matching docs/api_contract.md §5", () => {
    expect(evaluateDeal(20_000_000, 17_000_000, 23_000_000, null)).toBeNull();

    const good = evaluateDeal(20_000_000, 17_000_000, 23_000_000, 15.5);
    expect(good?.verdict).toBe("Giá hời");
    expect(good?.tone).toBe("good");
    expect(good?.diffPctFormatted).toBe("-22.5%");

    const fair = evaluateDeal(20_000_000, 17_000_000, 23_000_000, 19.4);
    expect(fair?.verdict).toBe("Giá hợp lý");
    expect(fair?.tone).toBe("fair");
    expect(fair?.diffPctFormatted).toBe("-3.0%");

    const high = evaluateDeal(20_000_000, 17_000_000, 23_000_000, 25.0);
    expect(high?.verdict).toBe("Giá cao");
    expect(high?.tone).toBe("high");
    expect(high?.diffPctFormatted).toBe("+25.0%");
  });

  it("clamps Fair Market Range gauge pins within [3%, 97%]", () => {
    const extreme = computeGaugeGeometry(
      11_400_000,
      13_200_000,
      15_100_000,
      90_000_000,
    );
    expect(extreme.askingPct).toBe(97);
    expect(extreme.fairLeftPct).toBeGreaterThanOrEqual(3);
    expect(extreme.predictedPct).toBeGreaterThan(extreme.fairLeftPct);
  });
});
