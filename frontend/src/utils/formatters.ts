export const MAX_ASKING_PRICE_MILLION = 500;

export function formatVnd(amount: number): string {
  const rounded = Math.round(amount);
  const absStr = Math.abs(rounded)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  return `${rounded < 0 ? "-" : ""}${absStr} ₫`;
}

export function formatPriceDelta(
  currentVnd: number,
  previousVnd: number,
): { text: string; direction: "up" | "down" | "same" } {
  const delta = Math.round(currentVnd - previousVnd);
  if (delta === 0) {
    return { text: "Không đổi vs lần trước", direction: "same" };
  }

  const sign = delta > 0 ? "+" : "-";
  const abs = Math.abs(delta);

  if (abs >= 1_000_000) {
    const millions = abs / 1_000_000;
    const formatted = Number.isInteger(millions)
      ? millions.toFixed(0)
      : millions.toFixed(1).replace(/\.0$/, "");
    return {
      text: `${sign}${formatted}tr vs lần trước`,
      direction: delta > 0 ? "up" : "down",
    };
  }

  const thousands = Math.round(abs / 1_000);
  return {
    text: `${sign}${thousands}k vs lần trước`,
    direction: delta > 0 ? "up" : "down",
  };
}

export function formatStorageGb(gb: number, isHdd = false): string {
  if (isHdd && gb === 0) {
    return "Không có HDD (0 GB)";
  }
  if (gb >= 1024 && gb % 1024 === 0) {
    return `${gb / 1024} TB (${gb} GB)`;
  }
  return `${gb} GB`;
}

export function formatCompactStorageGb(gb: number): string {
  if (gb >= 1024 && gb % 1024 === 0) {
    return `${gb / 1024}TB`;
  }
  return `${gb}GB`;
}

export interface ParsedAskingPrice {
  million: number | null;
  vnd: number | null;
  error: string | null;
}

export function parseAskingPriceInput(raw: string): ParsedAskingPrice {
  const trimmed = raw.trim();
  if (trimmed === "") {
    return { million: null, vnd: null, error: null };
  }

  const normalized = trimmed.replace(",", ".");
  if (!/^-?\d+(\.\d+)?$/.test(normalized)) {
    return {
      million: null,
      vnd: null,
      error: "Vui lòng nhập số hợp lệ (ví dụ: 12.8 hoặc 15,5).",
    };
  }

  const num = Number(normalized);
  if (!Number.isFinite(num) || num < 0) {
    return {
      million: null,
      vnd: null,
      error: "Giá đang rao không được là số âm.",
    };
  }

  if (num === 0) {
    return { million: null, vnd: null, error: null };
  }

  if (num > MAX_ASKING_PRICE_MILLION) {
    return {
      million: null,
      vnd: null,
      error: `Giá đang rao không vượt quá ${MAX_ASKING_PRICE_MILLION} triệu VNĐ.`,
    };
  }

  const vnd = Math.round(num * 1_000_000);
  return {
    million: num,
    vnd,
    error: null,
  };
}
