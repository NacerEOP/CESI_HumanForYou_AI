/** Copy this file into HumanForYouAssistant/src/lib/humanforyou-api.ts. */
export type ModelName = "A" | "C";
export type Features = Record<string, string | number | null>;
export interface ConfirmedProfile {
  model: ModelName;
  features: Features;
  confirmed: true;
}
export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}
export interface Prediction {
  model: ModelName;
  version: string;
  model_sha256: string;
  probability_attrition: number;
  threshold: number;
  prediction: 0 | 1;
  status: "academic_development_only";
}
export interface ChatRequest {
  message: string;
  history?: ChatMessage[];
  profile?: ConfirmedProfile;
}
export interface ChatResponse {
  answer: string;
  prediction: Prediction | null;
  response_source: "ollama";
  notice: string;
}
export interface FeatureInfo {
  label: string;
  unit: string;
  dtype: string;
  nullable: boolean;
  allowed_values?: number[];
  known_categories?: string[];
}
export class ApiError extends Error {
  status: number;
  code: string;
  prediction: Prediction | null;
  constructor(status: number, code: string, message: string, prediction: Prediction | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.prediction = prediction;
  }
}

export function createHumanForYouClient(baseUrl = "/api", timeoutMs = 120000) {
  const base = baseUrl.replace(/\/$/, "");
  async function request<T>(path: string, payload?: unknown): Promise<T> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(base + path, {
        method: payload === undefined ? "GET" : "POST",
        headers: payload === undefined ? {} : { "Content-Type": "application/json" },
        body: payload === undefined ? undefined : JSON.stringify(payload),
        signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new ApiError(response.status, data.error ?? "backend_error",
          data.message ?? "Service indisponible.", data.prediction ?? null);
      }
      return data as T;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      throw new ApiError(0, controller.signal.aborted ? "timeout" : "network_error",
        controller.signal.aborted ? "Délai dépassé." : "Backend inaccessible ou réponse invalide.");
    } finally {
      clearTimeout(timer);
    }
  }
  return {
    chat: (payload: ChatRequest) => request<ChatResponse>("/chat", payload),
    predict: (profile: ConfirmedProfile) => request<{ prediction: Prediction; response_source: "ml" }>("/predict", profile),
    health: () => request<{ service: string; ml: unknown; ollama: unknown }>("/health"),
    schema: () => request<Record<ModelName, { features: string[]; dtypes: Record<string, string>; threshold: number; field_metadata: Record<string, FeatureInfo> }>>("/schema"),
    example: (model: ModelName) => request<{ model: ModelName; features: Features }>("/examples/" + model),
  };
}
