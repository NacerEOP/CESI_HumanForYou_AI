# HumanForYou local backend

FastAPI backend for the React app. Company chat runs through a local Ollama server; answers can cite only documents placed in the role-scoped knowledge folders. Login and chat history use PostgreSQL by default when configured, with a local SQLite fallback for a quick first run.

The employee attrition feature uses the trained `models/modele_retenu.joblib` bundle. The notebook/model card explicitly limits the model to collective analysis. HR/admin can request a fictional scenario in chat or upload an anonymized cohort CSV for aggregate-only results. CSVs must contain at least 10 rows and exactly the model's 22 input features; identifiers, outcomes, and extra fields are rejected. Raw CSV rows and fictional scenario inputs are not saved, and the API never returns per-row scores. Do not score real employees or use results for hiring, promotion, discipline, or termination decisions.

## Windows quick start

Use Python 3.14 or 3.15. From this folder, create and activate this backend's own environment:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The selected model was serialized with Python 3.14.4, scikit-learn 1.10.0, pandas 3.1.2, and joblib 1.6.0. Those model packages are pinned in `requirements.txt` to match its recorded versions.

### PostgreSQL

Copy `.env.example` to `.env`, change the local demo passwords and `JWT_SECRET`, then start PostgreSQL with Docker Desktop:

```powershell
docker compose up -d postgres
```

The `.env.example` database URL targets that local container. If you skip PostgreSQL, leave `DATABASE_URL` unset and the backend creates `data/humanforyou.db` (SQLite) instead.

### Local AI model

Install Ollama separately, then download a model that fits the laptop's available VRAM. The default is Qwen 3.5 9B, which is already present in the current development environment:

```powershell
ollama pull qwen3.5:9b
```

Keep Ollama running on `http://127.0.0.1:11434`. To use another locally available model, set `OLLAMA_MODEL` in `.env`. Chat fails with an explicit service error if Ollama is unavailable; the backend does not silently substitute a hosted model.

### Start the API

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation. The default Vite origins on port 5173 are allowed by CORS.

For a local demo, when demo seeding is enabled, the initial accounts are:

| Role | Email | Password |
| --- | --- | --- |
| HR | `hr@humanforyou.local` | `HrDemo123!` |
| Sales | `sales@humanforyou.local` | `SalesDemo123!` |
| Admin | `admin@humanforyou.local` | `AdminDemo123!` |

These are demo-only credentials. Set `SEED_DEMO_USERS=false` and provision named accounts from a trusted terminal with `python create_user.py --email employee@example.com --name "Employee Name" --role sales` before any shared use. The script prompts for a password and stores only its salted hash. The JWT default secret is also development-only; set a unique `JWT_SECRET`.

## Company knowledge and citations

The repository includes fictional demo references so the assistant can answer
common company, product, sales, and internal-handbook questions immediately.
These documents are explicitly marked as invented; do not treat their policies,
prices, specifications, or contacts as real. Replace or supplement them with
approved company material before any non-demo use.

Bundled documents:

- `knowledge/shared/company-profile.md`: company overview, departments, contacts, and responsible-use guidance.
- `knowledge/sales/product-catalog.md`: fictional product features, TimePoint T2 assembly details, and demo prices.
- `knowledge/sales/sales-guide.md`: discovery, product fit, quote cautions, and support routing.
- `knowledge/hr/employee-handbook.md`: fictional working arrangements, leave examples, benefits, and privacy guidance.

Add further approved files under the matching folder:

- `knowledge/shared/`: approved company material available to every employee role
- `knowledge/sales/`: sales-only material
- `knowledge/hr/`: HR-only material

Supported formats are `.txt`, `.md`, `.csv`, `.pdf` (text PDFs), and `.docx`; maximum file size is 15 MB. The backend retrieves relevant text locally and includes source filenames and excerpts in chat responses. A document download link is available at `/api/documents/{document_id}`. Scanned PDFs need OCR before they can be searched.

## API outline

- `POST /api/auth/login` — JSON `{ "email": "...", "password": "..." }`; returns a bearer token and role.
- `GET /api/auth/me` — current authenticated account.
- `POST /api/chat` — `{ "message": "...", "conversation_id": null }`; returns answer, citations, and a conversation ID. Pass that ID on subsequent messages.
- `GET /api/chats`, `GET /api/chats/{id}`, `DELETE /api/chats/{id}` — per-account chat history.
- `GET /api/documents` — only documents the current role may access.
- `GET /api/hr/model-card` — HR/admin only; model metadata and validation metrics.
- `POST /api/hr/attrition/predict` — HR/admin only; runs a synthetic profile scenario through the selected saved model. The JSON body requires the 22 model features documented in the project's `model_card.json`; personal identifiers and sensitive attributes are not accepted.
- A chat message asking HR to analyze/predict attrition presents the fictional-scenario and anonymized-cohort actions in the chat.
- `POST /api/hr/attrition/chat-scenario` — runs a fictional profile and saves only the scenario result to chat history.
- `POST /api/hr/attrition/chat-cohort` — accepts JSON `{ "csv_content": "...", "conversation_id": null }`; requires at least 10 CSV rows with exactly the 22 model feature columns, returns cohort aggregates only, and saves no input rows.

The React app can call the API at `http://localhost:8000` during Vite development. After login, attach `Authorization: Bearer <access_token>` to protected requests; pass `conversation_id` between chat messages and render each returned citation using `/api/documents/{document_id}`. CORS is preconfigured for localhost Vite.

All chat, source retrieval, database access, and prediction run on the local backend. Only login is available without a bearer token. Use HTTPS, a managed secret, a hardened database, and a privacy/security review before any deployment beyond a local presentation POC.

## Tests

With the backend environment active:

```powershell
python -m unittest discover -s tests -v
```
