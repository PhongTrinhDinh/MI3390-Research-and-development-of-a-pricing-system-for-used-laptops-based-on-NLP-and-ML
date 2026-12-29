import type {
  ApiErrorResponse,
  HealthResponse,
  NormalizedApiError,
  PredictionRequest,
  PredictionResponse,
  TaxonomyResponse,
} from "@/types/api";

const REQUEST_TIMEOUT_MS = 5000;

export class ApiClientError extends Error {
  readonly normalized: NormalizedApiError;

  constructor(normalized: NormalizedApiError) {
    super(normalized.message);
    this.name = "ApiClientError";
    this.normalized = normalized;
  }
}

function createTimeoutSignal(timeoutMs = REQUEST_TIMEOUT_MS): {
  signal: AbortSignal;
  cleanup: () => void;
} {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  return {
    signal: controller.signal,
    cleanup: () => clearTimeout(timer),
  };
}

function extractErrorDetail(body: unknown): string | null {
  if (!body || typeof body !== "object") {
    return null;
  }
  const detail = (body as Partial<ApiErrorResponse>).detail;
  if (typeof detail === "string" && detail.trim().length > 0) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (first && typeof first.msg === "string") {
      return first.msg;
    }
  }
  return null;
}

export async function normalizeHttpErrorResponse(
  resp: Response,
): Promise<NormalizedApiError> {
  let body: unknown = null;
  try {
    body = await resp.json();
  } catch {
    body = null;
  }

  if (resp.status === 503) {
    return {
      kind: "unavailable",
      status: 503,
      message: "Mô hình định giá hiện chưa sẵn sàng (503). Vui lòng thử lại sau.",
    };
  }

  if (resp.status === 422) {
    const detail = extractErrorDetail(body) ?? "Thông số cấu hình chưa hợp lệ.";
    return {
      kind: "validation",
      status: 422,
      message: `Dữ liệu đầu vào không hợp lệ: ${detail}`,
    };
  }

  return {
    kind: "server",
    status: resp.status,
    message: `Lỗi máy chủ (HTTP ${resp.status}). Vui lòng thử lại.`,
  };
}

export function normalizeThrownError(err: unknown): NormalizedApiError {
  if (err instanceof ApiClientError) {
    return err.normalized;
  }

  const isAbort =
    err instanceof DOMException
      ? err.name === "AbortError" || err.name === "TimeoutError"
      : err instanceof Error &&
        (err.name === "AbortError" || err.name === "TimeoutError");

  if (isAbort) {
    return {
      kind: "network",
      status: null,
      message: "Máy chủ phản hồi quá 5 giây. Vui lòng kiểm tra kết nối và thử lại.",
    };
  }

  return {
    kind: "network",
    status: null,
    message: "Không thể kết nối tới dịch vụ định giá. Vui lòng thử lại.",
  };
}

export async function fetchHealth(): Promise<{
  httpStatus: number;
  body: HealthResponse;
}> {
  const { signal, cleanup } = createTimeoutSignal();
  try {
    const resp = await fetch("/health", {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
    if (resp.status === 200 || resp.status === 503) {
      const body = (await resp.json()) as HealthResponse;
      return { httpStatus: resp.status, body };
    }
    throw new ApiClientError(await normalizeHttpErrorResponse(resp));
  } catch (err) {
    throw new ApiClientError(normalizeThrownError(err));
  } finally {
    cleanup();
  }
}

export async function fetchTaxonomy(): Promise<TaxonomyResponse> {
  const { signal, cleanup } = createTimeoutSignal();
  try {
    const resp = await fetch("/api/v1/taxonomy", {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
    if (!resp.ok) {
      throw new ApiClientError(await normalizeHttpErrorResponse(resp));
    }
    return (await resp.json()) as TaxonomyResponse;
  } catch (err) {
    throw new ApiClientError(normalizeThrownError(err));
  } finally {
    cleanup();
  }
}

export async function postPrediction(
  payload: PredictionRequest,
): Promise<PredictionResponse> {
  const { signal, cleanup } = createTimeoutSignal();
  try {
    const resp = await fetch("/api/v1/predictions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
      signal,
    });
    if (!resp.ok) {
      throw new ApiClientError(await normalizeHttpErrorResponse(resp));
    }
    return (await resp.json()) as PredictionResponse;
  } catch (err) {
    throw new ApiClientError(normalizeThrownError(err));
  } finally {
    cleanup();
  }
}
