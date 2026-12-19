import { useEffect, useRef, useState } from "react"
import type { FormEvent, KeyboardEvent, RefObject } from "react"
import { ArrowBendRightUpIcon } from "@phosphor-icons/react"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import Layout from "./Layout"
import Navbar, { type AppView } from "./components/navbar"
import Preprompt from "./components/PrePrompt"
import {
  api,
  HR_ATTRITION_ACTION_MARKER,
  type AttritionProfile,
  type AttritionResult,
  type AuthUser,
  type BackendHealth,
  type ChatMessage,
  type ChatResponse,
  type ChatSummary,
  type Citation,
  type ModelCard,
} from "@/lib/api"

const TOKEN_KEY = "humanforyou_access_token"

const DEMO_ACCOUNTS = [
  {
    label: "HR demo",
    email: "hr@humanforyou.local",
    password: "HrDemo123!",
  },
  {
    label: "Sales demo",
    email: "sales@humanforyou.local",
    password: "SalesDemo123!",
  },
]

const DEFAULT_PROFILE: AttritionProfile = {
  BusinessTravel: "Travel_Rarely",
  Department: "Research & Development",
  DistanceFromHome: 5,
  Education: 3,
  EducationField: "Life Sciences",
  JobLevel: 2,
  JobRole: "Research Scientist",
  MonthlyIncome: 5000,
  NumCompaniesWorked: 2,
  PercentSalaryHike: 15,
  StockOptionLevel: 1,
  TotalWorkingYears: 8,
  TrainingTimesLastYear: 2,
  YearsAtCompany: 4,
  YearsSinceLastPromotion: 1,
  YearsWithCurrManager: 2,
  JobInvolvement: 3,
  PerformanceRating: 3,
  EnvironmentSatisfaction: 3,
  JobSatisfaction: 3,
  WorkLifeBalance: 3,
  AvgWorkHours: 8,
}

type NumericFeature = Exclude<
  keyof AttritionProfile,
  "BusinessTravel" | "Department" | "EducationField" | "JobRole"
>

const NUMBER_FIELDS: {
  key: NumericFeature
  label: string
  min: number
  max: number
  step?: number
}[] = [
  { key: "DistanceFromHome", label: "Distance from home (km)", min: 1, max: 29 },
  { key: "Education", label: "Education level", min: 1, max: 5 },
  { key: "JobLevel", label: "Job level", min: 1, max: 5 },
  { key: "MonthlyIncome", label: "Monthly income", min: 1009, max: 19999 },
  { key: "NumCompaniesWorked", label: "Companies worked", min: 0, max: 9 },
  { key: "PercentSalaryHike", label: "Salary increase (%)", min: 11, max: 25 },
  { key: "StockOptionLevel", label: "Stock option level", min: 0, max: 3 },
  { key: "TotalWorkingYears", label: "Total working years", min: 0, max: 40 },
  { key: "TrainingTimesLastYear", label: "Training sessions last year", min: 0, max: 6 },
  { key: "YearsAtCompany", label: "Years at company", min: 0, max: 40 },
  {
    key: "YearsSinceLastPromotion",
    label: "Years since last promotion",
    min: 0,
    max: 15,
  },
  {
    key: "YearsWithCurrManager",
    label: "Years with current manager",
    min: 0,
    max: 17,
  },
  { key: "JobInvolvement", label: "Job involvement (1–4)", min: 1, max: 4 },
  { key: "PerformanceRating", label: "Performance rating", min: 3, max: 4 },
  {
    key: "EnvironmentSatisfaction",
    label: "Environment satisfaction (1–4)",
    min: 1,
    max: 4,
  },
  { key: "JobSatisfaction", label: "Job satisfaction (1–4)", min: 1, max: 4 },
  { key: "WorkLifeBalance", label: "Work–life balance (1–4)", min: 1, max: 4 },
  {
    key: "AvgWorkHours",
    label: "Average hours worked per day",
    min: 0,
    max: 24,
    step: 0.5,
  },
]

const BUSINESS_TRAVEL = [
  "Non-Travel",
  "Travel_Rarely",
  "Travel_Frequently",
] as const
const DEPARTMENTS = [
  "Human Resources",
  "Research & Development",
  "Sales",
] as const
const EDUCATION_FIELDS = [
  "Human Resources",
  "Life Sciences",
  "Marketing",
  "Medical",
  "Other",
  "Technical Degree",
] as const
const JOB_ROLES = [
  "Healthcare Representative",
  "Human Resources",
  "Laboratory Technician",
  "Manager",
  "Manufacturing Director",
  "Research Director",
  "Research Scientist",
  "Sales Executive",
  "Sales Representative",
] as const

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong."
}

function LoginScreen({
  onLogin,
  isLoading,
  error,
}: {
  onLogin: (email: string, password: string) => Promise<void>
  isLoading: boolean
  error: string | null
}) {
  const [email, setEmail] = useState("")
  const [password, setPassword] = useState("")

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void onLogin(email, password)
  }

  return (
    <main className="flex min-h-svh items-center justify-center bg-background px-4 py-10">
      <section className="w-full max-w-md rounded-2xl border bg-card p-6 shadow-sm sm:p-8">
        <div className="mb-8 text-center">
          <p className="font-['LogoFont'] text-3xl text-[#4a7148]">
            HumanForYou
          </p>
          <h1 className="mt-4 text-xl font-semibold">Sign in to your assistant</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Your account determines which company information and tools you can
            access.
          </p>
        </div>

        {error && (
          <div
            role="alert"
            className="mb-4 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive"
          >
            {error}
          </div>
        )}

        <form className="space-y-4" onSubmit={submit}>
          <label className="block space-y-1.5 text-sm font-medium">
            Work email
            <input
              autoComplete="username"
              type="email"
              required
              value={email}
              onChange={(event) => setEmail(event.currentTarget.value)}
              className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
              placeholder="you@company.example"
            />
          </label>
          <label className="block space-y-1.5 text-sm font-medium">
            Password
            <input
              autoComplete="current-password"
              type="password"
              required
              value={password}
              onChange={(event) => setPassword(event.currentTarget.value)}
              className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
            />
          </label>
          <Button type="submit" className="h-10 w-full" disabled={isLoading}>
            {isLoading ? "Signing in..." : "Sign in"}
          </Button>
        </form>

        <div className="mt-6 border-t pt-5">
          <p className="mb-3 text-center text-xs text-muted-foreground">
            Local presentation demo accounts
          </p>
          <div className="flex flex-wrap justify-center gap-2">
            {DEMO_ACCOUNTS.map((account) => (
              <Button
                key={account.email}
                type="button"
                variant="outline"
                size="sm"
                onClick={() => {
                  setEmail(account.email)
                  setPassword(account.password)
                }}
              >
                Use {account.label}
              </Button>
            ))}
          </div>
          <p className="mt-3 text-center text-xs text-muted-foreground">
            Demo credentials are for local use only. Replace them before any
            shared deployment.
          </p>
        </div>
      </section>
    </main>
  )
}

function SelectField<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string
  value: T
  options: readonly T[]
  onChange: (value: T) => void
}) {
  return (
    <label className="block space-y-1.5 text-sm font-medium">
      {label}
      <select
        value={value}
        onChange={(event) => onChange(event.currentTarget.value as T)}
        className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
      >
        {options.map((option) => (
          <option value={option} key={option}>
            {option.replaceAll("_", " ")}
          </option>
        ))}
      </select>
    </label>
  )
}

function NumberField({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  onChange: (value: number) => void
}) {
  return (
    <label className="block space-y-1.5 text-sm font-medium">
      {label}
      <input
        type="number"
        required
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
        className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm font-normal outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
      />
    </label>
  )
}

function HrAttritionChatActions({
  isBusy,
  onRunScenario,
  onUploadCohort,
}: {
  isBusy: boolean
  onRunScenario: (profile: AttritionProfile) => void
  onUploadCohort: (csvContent: string) => void
}) {
  const [profile, setProfile] = useState(DEFAULT_PROFILE)
  const [file, setFile] = useState<File | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)

  async function submitCohort() {
    if (!file) return
    setUploadError(null)
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setUploadError("Choose a .csv file.")
      return
    }
    if (file.size > 5_000_000) {
      setUploadError("CSV files must be 5 MB or smaller.")
      return
    }
    try {
      onUploadCohort(await file.text())
    } catch (error) {
      setUploadError(
        error instanceof Error ? error.message : "Unable to read this CSV file."
      )
    }
  }

  return (
    <div className="mt-4 space-y-4 border-t border-current/15 pt-3">
      <details className="rounded-lg border bg-background/70 p-3 text-foreground">
        <summary className="cursor-pointer font-medium">
          Enter a fictional profile
        </summary>
        <p className="mt-2 text-xs leading-5 text-muted-foreground">
          Use invented values only. Do not enter data from a real employee.
        </p>
        <form
          className="mt-4 space-y-4"
          onSubmit={(event) => {
            event.preventDefault()
            onRunScenario(profile)
          }}
        >
          <div className="grid gap-3 sm:grid-cols-2">
            <SelectField
              label="Business travel"
              value={profile.BusinessTravel}
              options={BUSINESS_TRAVEL}
              onChange={(BusinessTravel) =>
                setProfile({ ...profile, BusinessTravel })
              }
            />
            <SelectField
              label="Department"
              value={profile.Department}
              options={DEPARTMENTS}
              onChange={(Department) => setProfile({ ...profile, Department })}
            />
            <SelectField
              label="Education field"
              value={profile.EducationField}
              options={EDUCATION_FIELDS}
              onChange={(EducationField) =>
                setProfile({ ...profile, EducationField })
              }
            />
            <SelectField
              label="Job role"
              value={profile.JobRole}
              options={JOB_ROLES}
              onChange={(JobRole) => setProfile({ ...profile, JobRole })}
            />
            {NUMBER_FIELDS.map(({ key, ...field }) => (
              <NumberField
                key={key}
                {...field}
                value={profile[key]}
                onChange={(value) =>
                  setProfile((current) => ({ ...current, [key]: value }))
                }
              />
            ))}
          </div>
          <Button type="submit" size="sm" disabled={isBusy}>
            Run fictional scenario
          </Button>
        </form>
      </details>

      <div className="rounded-lg border bg-background/70 p-3 text-foreground">
        <p className="font-medium">Analyze an anonymized cohort CSV</p>
        <p className="mt-1 text-xs leading-5 text-muted-foreground">
          At least 10 rows; up to 5 MB. Include exactly these 22 feature columns
          and no identifiers, outcome, or extra fields. The local backend
          processes the file without saving its rows; chat history stores only
          the aggregate summary.
        </p>
        <code className="mt-2 block break-all text-[11px] leading-5 text-muted-foreground">
          {Object.keys(DEFAULT_PROFILE).join(",")}
        </code>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <input
            type="file"
            accept=".csv,text/csv"
            aria-label="Choose anonymized cohort CSV"
            disabled={isBusy}
            onChange={(event) => {
              setFile(event.currentTarget.files?.[0] ?? null)
              setUploadError(null)
            }}
            className="max-w-full text-xs"
          />
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={!file || isBusy}
            onClick={() => void submitCohort()}
          >
            Analyze cohort
          </Button>
        </div>
        {uploadError && (
          <p role="alert" className="mt-2 text-xs text-destructive">
            {uploadError}
          </p>
        )}
      </div>
    </div>
  )
}

function ChatView({
  user,
  messages,
  draft,
  isSending,
  isDownloading,
  scrollEndRef,
  onDraftChange,
  onSubmit,
  onKeyDown,
  onDownload,
  onRunAttritionScenario,
  onAnalyzeAttritionCohort,
}: {
  user: AuthUser
  messages: ChatMessage[]
  draft: string
  isSending: boolean
  isDownloading: string | null
  scrollEndRef: RefObject<HTMLDivElement | null>
  onDraftChange: (value: string) => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
  onKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => void
  onDownload: (citation: Citation) => void
  onRunAttritionScenario: (profile: AttritionProfile) => void
  onAnalyzeAttritionCohort: (csvContent: string) => void
}) {
  const suggestedQuestions =
    user.role === "sales"
      ? [
          "What manufacturing details are available for our products?",
          "Summarize the key points from my approved sales documents.",
        ]
      : [
          "What company information can you help me find?",
          "Summarize the key points from my approved HR documents.",
          "Can you analyze attrition?",
        ]

  return (
    <section className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-5 sm:px-8">
        {messages.length === 0 ? (
          <div className="mx-auto flex min-h-full max-w-3xl flex-col justify-center">
            <Preprompt name={user.display_name.split(" ")[0]} />
            <div className="grid gap-3 pb-6 sm:grid-cols-2">
              {suggestedQuestions.map((question) => (
                <button
                  type="button"
                  key={question}
                  onClick={() => onDraftChange(question)}
                  className="rounded-xl border bg-card px-4 py-3 text-left text-sm text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
                >
                  {question}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.map((message) => {
              const hasAttritionAction =
                message.role === "assistant" &&
                message.content.startsWith(HR_ATTRITION_ACTION_MARKER)
              const content = hasAttritionAction
                ? message.content.slice(HR_ATTRITION_ACTION_MARKER.length).trim()
                : message.content
              return (
                <article
                  key={message.id}
                  className={`flex ${
                    message.role === "user" ? "justify-end" : "justify-start"
                  }`}
                >
                  <div
                    className={`max-w-[92%] rounded-2xl px-4 py-3 text-sm leading-6 sm:max-w-[85%] ${
                      message.role === "user"
                        ? "bg-primary text-primary-foreground"
                        : "border bg-card"
                    }`}
                  >
                    <p className="mb-1 text-xs font-semibold opacity-75">
                      {message.role === "user" ? "You" : "HumanForYou"}
                    </p>
                    <p className="whitespace-pre-wrap break-words">{content}</p>
                    {hasAttritionAction &&
                      (user.role === "hr" || user.role === "admin") && (
                        <HrAttritionChatActions
                          isBusy={isSending}
                          onRunScenario={onRunAttritionScenario}
                          onUploadCohort={onAnalyzeAttritionCohort}
                        />
                      )}
                    {message.citations.length > 0 && (
                      <div className="mt-4 border-t border-current/15 pt-3">
                        <p className="mb-2 text-xs font-semibold">Sources</p>
                        <ul className="space-y-2">
                          {message.citations.map((citation) => (
                            <li
                              key={`${message.id}-${citation.document_id}`}
                              className="rounded-lg bg-background/70 p-2 text-foreground"
                            >
                              <Button
                                type="button"
                                variant="link"
                                className="h-auto whitespace-normal p-0 text-left text-sm"
                                disabled={
                                  isDownloading === citation.document_id
                                }
                                onClick={() => onDownload(citation)}
                              >
                                <span aria-hidden="true">↓</span>
                                {isDownloading === citation.document_id
                                  ? "Downloading..."
                                  : citation.name}
                              </Button>
                              <p className="mt-1 text-xs leading-5 text-muted-foreground">
                                {citation.excerpt}
                              </p>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </article>
              )
            })}
            {isSending && (
              <p className="text-sm text-muted-foreground" role="status">
                Processing locally...
              </p>
            )}
            <div ref={scrollEndRef} />
          </div>
        )}
      </div>

      <div className="shrink-0 border-t bg-background px-4 py-4 sm:px-8">
        <form
          onSubmit={onSubmit}
          className="mx-auto flex w-full max-w-3xl items-end gap-2 rounded-2xl border bg-card p-2 shadow-sm"
        >
          <Textarea
            aria-label="Message the HumanForYou assistant"
            value={draft}
            onChange={(event) => onDraftChange(event.currentTarget.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask a question about your approved company information..."
            maxLength={4000}
            className="max-h-40 min-h-12 flex-1 border-0 bg-transparent text-sm shadow-none focus-visible:ring-0"
            disabled={isSending}
          />
          <Button
            type="submit"
            aria-label="Send message"
            className="size-10 rounded-xl"
            disabled={isSending || !draft.trim()}
          >
            <ArrowBendRightUpIcon weight="bold" />
          </Button>
        </form>
        <p className="mx-auto mt-2 max-w-3xl text-center text-xs text-muted-foreground">
          AI responses may be incorrect. Company answers use approved local
          documents when available.
        </p>
      </div>
    </section>
  )
}

function HrScenarioView({
  profile,
  modelCard,
  result,
  isLoadingModel,
  isPredicting,
  onChange,
  onSubmit,
}: {
  profile: AttritionProfile
  modelCard: ModelCard | null
  result: AttritionResult | null
  isLoadingModel: boolean
  isPredicting: boolean
  onChange: (profile: AttritionProfile) => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
}) {
  function updateNumber(key: NumericFeature, value: number) {
    onChange({ ...profile, [key]: value })
  }

  return (
    <section className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-8">
      <div className="mx-auto max-w-4xl space-y-6">
        <div>
          <h1 className="text-2xl font-semibold">Attrition scenario explorer</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
            Explore how the trained model responds to a hypothetical profile.
            This tool is not a prediction about a real person and must not be
            used to rank employees or make employment decisions.
          </p>
        </div>

        <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-4 text-sm leading-6">
          <strong>Scenario use only.</strong> Do not enter names, employee IDs,
          or other directly identifying information. The project model was
          trained on generated historical data and has moderate validation
          performance.
          {modelCard && (
            <span className="mt-1 block text-muted-foreground">
              {modelCard.model} · {modelCard.trained_on} · test ROC-AUC{" "}
              {Number(modelCard.test_metrics["AUC ROC"]).toFixed(3)}
            </span>
          )}
          {isLoadingModel && (
            <span className="mt-1 block text-muted-foreground">
              Loading model information...
            </span>
          )}
        </div>

        <form
          onSubmit={onSubmit}
          className="space-y-6 rounded-xl border bg-card p-4 sm:p-6"
        >
          <section className="space-y-4">
            <h2 className="font-semibold">Work profile</h2>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <SelectField
                label="Business travel"
                value={profile.BusinessTravel}
                options={BUSINESS_TRAVEL}
                onChange={(BusinessTravel) =>
                  onChange({ ...profile, BusinessTravel })
                }
              />
              <SelectField
                label="Department"
                value={profile.Department}
                options={DEPARTMENTS}
                onChange={(Department) => onChange({ ...profile, Department })}
              />
              <SelectField
                label="Education field"
                value={profile.EducationField}
                options={EDUCATION_FIELDS}
                onChange={(EducationField) =>
                  onChange({ ...profile, EducationField })
                }
              />
              <SelectField
                label="Job role"
                value={profile.JobRole}
                options={JOB_ROLES}
                onChange={(JobRole) => onChange({ ...profile, JobRole })}
              />
              {NUMBER_FIELDS.slice(0, 3).map(({ key, ...field }) => (
                <NumberField
                  key={key}
                  {...field}
                  value={profile[key]}
                  onChange={(value) => updateNumber(key, value)}
                />
              ))}
            </div>
          </section>

          <section className="space-y-4 border-t pt-5">
            <h2 className="font-semibold">Work history and conditions</h2>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {NUMBER_FIELDS.slice(3, 12).map(({ key, ...field }) => (
                <NumberField
                  key={key}
                  {...field}
                  value={profile[key]}
                  onChange={(value) => updateNumber(key, value)}
                />
              ))}
            </div>
          </section>

          <section className="space-y-4 border-t pt-5">
            <h2 className="font-semibold">Survey indicators</h2>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {NUMBER_FIELDS.slice(12).map(({ key, ...field }) => (
                <NumberField
                  key={key}
                  {...field}
                  value={profile[key]}
                  onChange={(value) => updateNumber(key, value)}
                />
              ))}
            </div>
          </section>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-5">
            <p className="max-w-xl text-xs leading-5 text-muted-foreground">
              Use only fictional or anonymized example values. The model score
              reflects patterns in its training data, not causation or certainty.
            </p>
            <Button type="submit" disabled={isPredicting}>
              {isPredicting ? "Evaluating scenario..." : "Evaluate scenario"}
            </Button>
          </div>
        </form>

        {result && (
          <section
            aria-live="polite"
            className="space-y-4 rounded-xl border bg-card p-5"
          >
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold">Scenario result</h2>
              <span className="text-sm text-muted-foreground">{result.model}</span>
            </div>
            <div className="flex items-end gap-3">
              <p className="text-4xl font-semibold text-primary">
                {(result.probability * 100).toFixed(1)}%
              </p>
              <p className="pb-1 text-sm text-muted-foreground">
                model-estimated attrition probability
              </p>
            </div>
            <div
              className="h-2 overflow-hidden rounded-full bg-muted"
              role="progressbar"
              aria-label="Scenario probability"
              aria-valuenow={Math.round(result.probability * 100)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="h-full rounded-full bg-primary transition-all"
                style={{ width: `${result.probability * 100}%` }}
              />
            </div>
            <p className="text-sm">
              Scenario band:{" "}
              <span className="font-medium">
                {result.scenario_band.replaceAll("_", " ")}
              </span>{" "}
              · model threshold {(result.model_threshold * 100).toFixed(1)}%
            </p>
            <p className="rounded-lg bg-muted/60 p-3 text-xs leading-5 text-muted-foreground">
              {result.notice}
            </p>
          </section>
        )}
      </div>
    </section>
  )
}

export function App() {
  const [token, setToken] = useState<string | null>(() =>
    localStorage.getItem(TOKEN_KEY)
  )
  const [user, setUser] = useState<AuthUser | null>(null)
  const [isRestoringSession, setIsRestoringSession] = useState(
    () => Boolean(localStorage.getItem(TOKEN_KEY))
  )
  const [loginLoading, setLoginLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null)
  const [chats, setChats] = useState<ChatSummary[]>([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [activeChatId, setActiveChatId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [draft, setDraft] = useState("")
  const [isSending, setIsSending] = useState(false)
  const [isDownloading, setIsDownloading] = useState<string | null>(null)
  const [view, setView] = useState<AppView>("chat")
  const [profile, setProfile] = useState(DEFAULT_PROFILE)
  const [modelCard, setModelCard] = useState<ModelCard | null>(null)
  const [prediction, setPrediction] = useState<AttritionResult | null>(null)
  const [isLoadingModel, setIsLoadingModel] = useState(false)
  const [isPredicting, setIsPredicting] = useState(false)
  const scrollEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!token) return

    let active = true
    api
      .me(token)
      .then((account) => {
        if (active) {
          setUser((current) =>
            current?.email === account.email ? current : account
          )
        }
      })
      .catch((requestError: unknown) => {
        if (!active) return
        localStorage.removeItem(TOKEN_KEY)
        setToken(null)
        setUser(null)
        setError(getErrorMessage(requestError))
      })
      .finally(() => {
        if (active) setIsRestoringSession(false)
      })

    return () => {
      active = false
    }
  }, [token])

  useEffect(() => {
    if (!token || !user) return

    let active = true
    Promise.all([api.chats(token), api.health()])
      .then(([conversationList, health]) => {
        if (!active) return
        setChats(conversationList)
        setBackendHealth(health)
      })
      .catch((requestError: unknown) => {
        if (active) setError(getErrorMessage(requestError))
      })
      .finally(() => {
        if (active) setHistoryLoading(false)
      })

    return () => {
      active = false
    }
  }, [token, user])

  useEffect(() => {
    if (view !== "hr" || !token) return

    let active = true
    api
      .modelCard(token)
      .then((card) => {
        if (active) setModelCard(card)
      })
      .catch((requestError: unknown) => {
        if (active) setError(getErrorMessage(requestError))
      })
      .finally(() => {
        if (active) setIsLoadingModel(false)
      })

    return () => {
      active = false
    }
  }, [view, token])

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages, isSending])

  async function handleLogin(email: string, password: string) {
    setLoginLoading(true)
    setError(null)
    try {
      const session = await api.login(email, password)
      localStorage.setItem(TOKEN_KEY, session.access_token)
      setHistoryLoading(true)
      setUser(session.user)
      setToken(session.access_token)
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setLoginLoading(false)
    }
  }

  function handleLogout() {
    localStorage.removeItem(TOKEN_KEY)
    setToken(null)
    setUser(null)
    setChats([])
    setMessages([])
    setActiveChatId(null)
    setDraft("")
    setPrediction(null)
    setView("chat")
    setError(null)
  }

  function startNewChat() {
    if (isSending) return
    setView("chat")
    setActiveChatId(null)
    setMessages([])
    setDraft("")
    setError(null)
  }

  async function selectChat(id: string) {
    if (!token || isSending) return
    setError(null)
    setActiveChatId(id)
    setView("chat")
    try {
      const conversation = await api.chat(token, id)
      setMessages(conversation.messages)
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    }
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const message = draft.trim()
    if (!message || !token || isSending) return

    setDraft("")
    setError(null)
    setMessages((current) => [
      ...current,
      {
        id: `local-${Date.now()}`,
        role: "user",
        content: message,
        citations: [],
      },
    ])
    setIsSending(true)
    try {
      const response = await api.sendMessage(token, message, activeChatId)
      setActiveChatId(response.conversation_id)
      setMessages((current) => [
        ...current,
        {
          id: `assistant-${Date.now()}`,
          role: "assistant",
          content: response.answer,
          citations: response.citations,
        },
      ])
      setChats(await api.chats(token))
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setIsSending(false)
    }
  }

  async function submitAttritionAction(
    userContent: string,
    request: () => Promise<ChatResponse>
  ) {
    if (!token || isSending) return
    setError(null)
    setIsSending(true)
    try {
      const response = await request()
      const timestamp = Date.now()
      setActiveChatId(response.conversation_id)
      setMessages((current) => [
        ...current,
        {
          id: `analysis-user-${timestamp}`,
          role: "user",
          content: userContent,
          citations: [],
        },
        {
          id: `analysis-assistant-${timestamp}`,
          role: "assistant",
          content: response.answer,
          citations: response.citations,
        },
      ])
      setChats(await api.chats(token))
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setIsSending(false)
    }
  }

  function runAttritionScenario(profile: AttritionProfile) {
    if (!token) return
    void submitAttritionAction(
      "Run a fictional attrition scenario.",
      () => api.runAttritionScenarioInChat(token, profile, activeChatId)
    )
  }

  function analyzeAttritionCohort(csvContent: string) {
    if (!token) return
    void submitAttritionAction(
      "Analyze an anonymized attrition cohort.",
      () =>
        api.analyzeAttritionCohortInChat(token, csvContent, activeChatId)
    )
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault()
      event.currentTarget.form?.requestSubmit()
    }
  }

  async function downloadCitation(citation: Citation) {
    if (!token) return
    setIsDownloading(citation.document_id)
    setError(null)
    try {
      const blob = await api.downloadDocument(token, citation.document_id)
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement("a")
      anchor.href = url
      anchor.download = citation.name
      document.body.appendChild(anchor)
      anchor.click()
      anchor.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setIsDownloading(null)
    }
  }

  async function runPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!token || isPredicting) return
    setError(null)
    setIsPredicting(true)
    setPrediction(null)
    try {
      setPrediction(await api.predictAttrition(token, profile))
    } catch (requestError) {
      setError(getErrorMessage(requestError))
    } finally {
      setIsPredicting(false)
    }
  }

  if (isRestoringSession) {
    return (
      <main className="flex min-h-svh items-center justify-center text-sm text-muted-foreground">
        Restoring your session...
      </main>
    )
  }

  if (!token || !user) {
    return (
      <LoginScreen
        onLogin={handleLogin}
        isLoading={loginLoading}
        error={error}
      />
    )
  }

  const canUseHr = user.role === "hr" || user.role === "admin"

  return (
    <Layout
      chats={chats}
      activeChatId={activeChatId}
      isLoading={historyLoading}
      onNewChat={startNewChat}
      onSelectChat={(id) => void selectChat(id)}
    >
      <div className="flex h-full min-h-0 flex-col overflow-hidden">
        <Navbar
          user={user}
          view={view}
          modelName={backendHealth?.configured_chat_model ?? "local Ollama"}
          onViewChange={(nextView) => {
            if (nextView === "hr" && view !== "hr") {
              setModelCard(null)
              setIsLoadingModel(true)
            }
            setView(nextView)
            setError(null)
          }}
          onNewChat={startNewChat}
          onLogout={handleLogout}
        />
        {error && (
          <div
            role="alert"
            className="mx-4 mt-3 rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive sm:mx-8"
          >
            {error}
          </div>
        )}
        {view === "hr" && canUseHr ? (
          <HrScenarioView
            profile={profile}
            modelCard={modelCard}
            result={prediction}
            isLoadingModel={isLoadingModel}
            isPredicting={isPredicting}
            onChange={setProfile}
            onSubmit={(event) => void runPrediction(event)}
          />
        ) : (
          <ChatView
            user={user}
            messages={messages}
            draft={draft}
            isSending={isSending}
            isDownloading={isDownloading}
            scrollEndRef={scrollEndRef}
            onDraftChange={setDraft}
            onSubmit={(event) => void sendMessage(event)}
            onKeyDown={handleComposerKeyDown}
            onDownload={(citation) => void downloadCitation(citation)}
            onRunAttritionScenario={runAttritionScenario}
            onAnalyzeAttritionCohort={analyzeAttritionCohort}
          />
        )}
      </div>
    </Layout>
  )
}

export default App
