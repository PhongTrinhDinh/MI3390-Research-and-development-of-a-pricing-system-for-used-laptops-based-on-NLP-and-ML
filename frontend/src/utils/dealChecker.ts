import type { DealAssessment } from "@/types/api";

export interface GaugeGeometry {
  fairLeftPct: number;
  fairWidthPct: number;
  predictedPct: number;
  askingPct: number | null;
}

export function computeGaugeGeometry(
  fairMinVnd: number,
  predictedVnd: number,
  fairMaxVnd: number,
  askVnd: number | null,
): GaugeGeometry {
  const scaleMin = Math.max(0, fairMinVnd * 0.75);
  const scaleMax = Math.max(fairMaxVnd * 1.25, scaleMin + 1_000_000);
  const span = scaleMax - scaleMin;

  const toPct = (val: number): number => {
    const raw = ((val - scaleMin) / span) * 100;
    return Math.max(3, Math.min(97, Number(raw.toFixed(2))));
  };

  const fairLeftPct = toPct(fairMinVnd);
  const fairRightPct = toPct(fairMaxVnd);
  const fairWidthPct = Math.max(4, Number((fairRightPct - fairLeftPct).toFixed(2)));
  const predictedPct = toPct(predictedVnd);
  const askingPct = askVnd !== null && askVnd > 0 ? toPct(askVnd) : null;

  return {
    fairLeftPct,
    fairWidthPct,
    predictedPct,
    askingPct,
  };
}

export function evaluateDeal(
  predictedPriceVnd: number,
  fairPriceMinVnd: number,
  fairPriceMaxVnd: number,
  askingPriceMillion: number | null,
): DealAssessment | null {
  if (askingPriceMillion === null || askingPriceMillion <= 0) {
    return null;
  }

  const askVnd = Math.round(askingPriceMillion * 1_000_000);
  const diffPct =
    predictedPriceVnd > 0
      ? ((askVnd - predictedPriceVnd) / predictedPriceVnd) * 100
      : 0;
  const sign = diffPct > 0 ? "+" : "";
  const diffPctFormatted = `${sign}${diffPct.toFixed(1)}%`;

  if (askVnd < fairPriceMinVnd) {
    return {
      askVnd,
      diffPct,
      diffPctFormatted,
      verdict: "Giá hời",
      tone: "good",
      advice:
        "Thấp hơn vùng giá thị trường — cơ hội mua tốt, nên kiểm tra kỹ ngoại hình và lịch sử sửa chữa.",
    };
  }

  if (askVnd <= fairPriceMaxVnd) {
    return {
      askVnd,
      diffPct,
      diffPctFormatted,
      verdict: "Giá hợp lý",
      tone: "fair",
      advice: "Nằm trong biên độ giao dịch C2C hợp lý cho cấu hình này.",
    };
  }

  return {
    askVnd,
    diffPct,
    diffPctFormatted,
    verdict: "Giá cao",
    tone: "high",
    advice:
      "Vượt cận trên vùng giá hợp lý — người mua nên thương lượng giảm về khoảng đề xuất.",
  };
}
