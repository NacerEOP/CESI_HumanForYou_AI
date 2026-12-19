# HumanForYou Assistant

The React/Vite interface connects to the local FastAPI service in
[`../PlatformBackend`](../PlatformBackend/README.md). Sign in with an employee
account to use the role-scoped assistant, browse saved conversations, and
download cited source files. HR/admin accounts can request a fictional attrition
scenario or aggregate analysis of an anonymized cohort CSV directly in chat.
CSV analysis returns cohort summaries only, never per-row scores.

To start the flow, an HR/admin user can ask the chat, “Can you analyze
attrition?” The response offers a fictional profile form or an anonymized CSV
upload. Cohort CSVs must have at least 10 rows and exactly the 22 model feature
columns shown in the chat; identifiers, target labels, and extra columns are
rejected. The backend processes uploaded rows in memory and saves only the
aggregate result in chat history.

## Run locally

Start the backend first. Ollama is required for regular free-form chat, but not
for the local attrition model actions. Follow the
[backend setup guide](../PlatformBackend/README.md), then start Vite in another
PowerShell terminal:

```powershell
cd HumanForYouAssistant
npm ci
npm run dev
```

Vite proxies `/api` requests to `http://127.0.0.1:8000`. Copy `.env.example` to
`.env` and set `VITE_API_URL` only when the API is hosted at a different origin.
The backend must allow that origin in its `CORS_ORIGINS` setting.

For a local presentation, the backend seeds these demo sign-ins by default:

- HR: `hr@humanforyou.local` / `HrDemo123!`
- Sales: `sales@humanforyou.local` / `SalesDemo123!`

These are local demo credentials, not suitable for a shared deployment. The
backend documentation explains account provisioning and required safeguards.

## Build and checks

```powershell
npm run typecheck
npm run lint
npm run build
```

Chat history is stored by the backend. Source documents are downloaded through
an authenticated request, so the interface does not expose protected files as
public links.
