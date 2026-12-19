export type UserRole = "sales" | "hr" | "admin"

export interface AuthUser {
  email: string
  display_name: string
  role: UserRole
}

export interface LoginResponse {
  access_token: string
  token_type: "bearer"
  user: AuthUser
}

export interface Citation {
  document_id: string
  name: string
  excerpt: string
  relevance: number
}

export interface ChatMessage {
  id: number | string
  role: "user" | "assistant"
  content: string
  citations: Citation[]
  created_at?: string
}

export interface ChatSummary {
  id: string
  title: string
  created_at: string
  updated_at: string
}

export interface ChatDetail {
  id: string
  title: string
  messages: ChatMessage[]
}

export interface ChatResponse {
  conversation_id: string
  answer: string
  citations: Citation[]
}

export const HR_ATTRITION_ACTION_MARKER = "[[HR_ATTRITION_ACTION]]"

export interface BackendHealth {
  status: string
  database: string
  model_file_available: boolean
  configured_chat_model: string
  ollama_url: string
}

export interface ModelCard {
  model: string
  trained_on: string
  threshold: number
  test_metrics: Record<string, number | string>
  performance_cv_average_precision: number
  notice: string
}

export interface AttritionProfile {
  BusinessTravel: "Non-Travel" | "Travel_Rarely" | "Travel_Frequently"
  Department: "Human Resources" | "Research & Development" | "Sales"
  DistanceFromHome: number
  Education: number
  EducationField:
    | "Human Resources"
    | "Life Sciences"
    | "Marketing"
    | "Medical"
    | "Other"
    | "Technical Degree"
  JobLevel: number
  JobRole:
    | "Healthcare Representative"
    | "Human Resources"
    | "Laboratory Technician"
    | "Manager"
    | "Manufacturing Director"
    | "Research Director"
    | "Research Scientist"
    | "Sales Executive"
    | "Sales Representative"
  MonthlyIncome: number
  NumCompaniesWorked: number
  PercentSalaryHike: number
  StockOptionLevel: number
  TotalWorkingYears: number
  TrainingTimesLastYear: number
  YearsAtCompany: number
  YearsSinceLastPromotion: number
  YearsWithCurrManager: number
  JobInvolvement: number
  PerformanceRating: number
  EnvironmentSatisfaction: number
  JobSatisfaction: number
  WorkLifeBalance: number
  AvgWorkHours: number
}

export interface AttritionResult {
  probability: number
  model_threshold: number
  scenario_band:
    | "above_model_alert_threshold"
    | "near_model_alert_threshold"
    | "below_model_alert_threshold"
  model: string
  test_metrics: {
    average_precision: number
    roc_auc: number
    brier_score: number
  }
  scenario_only: true
  notice: string
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

const apiBase = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "")
const apiRoot = `${apiBase}/api`

interface RequestOptions {
  token?: string
  method?: "GET" | "POST" | "DELETE"
  body?: unknown
}

async function request<T>(
  path: string,
  { token, method = "GET", body }: RequestOptions = {}
): Promise<T> {
  const headers = new Headers()
  if (token) headers.set("Authorization", `Bearer ${token}`)
  if (body !== undefined) headers.set("Content-Type", "application/json")

  let response: Response
  try {
    response = await fetch(`${apiRoot}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError(
      "Cannot reach the HumanForYou backend. Start it on port 8000 and try again.",
      0
    )
  }

  if (response.status === 204) return undefined as T
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const payload: { detail?: unknown } = await response.json()
      if (typeof payload.detail === "string") {
        message = payload.detail
      } else if (Array.isArray(payload.detail)) {
        message = payload.detail
          .map((item) =>
            typeof item === "object" && item !== null && "msg" in item
              ? String(item.msg)
              : String(item)
          )
          .join("; ")
      }
    } catch {
      message = response.statusText || message
    }
    throw new ApiError(message, response.status)
  }

  return (await response.json()) as T
}

function documentPath(documentId: string): string {
  return documentId
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/")
}

export const api = {
  health: () => request<BackendHealth>("/health"),
  login: (email: string, password: string) =>
    request<LoginResponse>("/auth/login", {
      method: "POST",
      body: { email, password },
    }),
  me: (token: string) => request<AuthUser>("/auth/me", { token }),
  chats: (token: string) => request<ChatSummary[]>("/chats", { token }),
  chat: (token: string, id: string) =>
    request<ChatDetail>(`/chats/${encodeURIComponent(id)}`, { token }),
  sendMessage: (
    token: string,
    message: string,
    conversationId: string | null
  ) =>
    request<ChatResponse>("/chat", {
      token,
      method: "POST",
      body: { message, conversation_id: conversationId },
    }),
  modelCard: (token: string) =>
    request<ModelCard>("/hr/model-card", { token }),
  predictAttrition: (token: string, profile: AttritionProfile) =>
    request<AttritionResult>("/hr/attrition/predict", {
      token,
      method: "POST",
      body: profile,
    }),
  runAttritionScenarioInChat: (
    token: string,
    profile: AttritionProfile,
    conversationId: string | null
  ) =>
    request<ChatResponse>("/hr/attrition/chat-scenario", {
      token,
      method: "POST",
      body: { profile, conversation_id: conversationId },
    }),
  analyzeAttritionCohortInChat: (
    token: string,
    csvContent: string,
    conversationId: string | null
  ) =>
    request<ChatResponse>("/hr/attrition/chat-cohort", {
      token,
      method: "POST",
      body: { csv_content: csvContent, conversation_id: conversationId },
    }),
  downloadDocument: async (token: string, documentId: string) => {
    const response = await fetch(
      `${apiRoot}/documents/${documentPath(documentId)}`,
      { headers: { Authorization: `Bearer ${token}` } }
    )
    if (!response.ok) {
      throw new ApiError(
        response.status === 404
          ? "This source file is no longer available to your account."
          : `Unable to download source file (${response.status})`,
        response.status
      )
    }
    return response.blob()
  },
}
