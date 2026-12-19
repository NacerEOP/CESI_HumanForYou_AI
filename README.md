# HumanForYou

<img src="HumanForYou.png" alt="HumanForYou" width="100%">

HumanForYou is a local-first company assistant and HR analytics proof of concept. It combines a data-science study of employee attrition with a web chat interface backed by a local Python API, a local language model, and a saved machine-learning model.

The company, policies, products, prices, and contacts in the assistant's bundled knowledge base are fictional demonstration content. This project is not a production HR decision system.

## What is included

- **Company assistant:** employees sign in and ask questions in a ChatGPT-style interface. Answers can cite and link to approved source documents that the employee's role is allowed to access.
- **Local language model:** free-form chat uses Ollama on the local machine (Qwen 3.5 9B by default). Ollama model weights are downloaded separately and are not stored in this repository.
- **Accounts and chat history:** the FastAPI backend provides role-aware accounts and persists conversations in PostgreSQL or, for a quick local start, SQLite.
- **HR analysis demo:** HR/admin users can request a fictional profile scenario or aggregate analysis of an anonymized CSV cohort. CSVs must have at least 10 rows and exactly the model's 22 input features. Only aggregate results are returned; raw rows and per-person scores are not saved or exposed.
- **Data-science deliverable:** a notebook documents data preparation, duplicate investigation, feature engineering, model comparison, validation, fairness review, and limitations.

## Repository map

| Path                                                                                                 | Contents                                                                                                                                        |
| ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| [`CompanyDATA/`](CompanyDATA/)                                                                       | Source HR tables and the zipped 2015 entry/exit badge records used by the notebook.                                                             |
| [`Notebook_Livrable-Final/HumanForYou_Final.ipynb`](Notebook_Livrable-Final/HumanForYou_Final.ipynb) | Main data-science notebook.                                                                                                                     |
| [`Notebook_Livrable-Final/donnees_preparees/`](Notebook_Livrable-Final/donnees_preparees/)           | Prepared modeling dataset and variable dictionary.                                                                                              |
| [`Notebook_Livrable-Final/modele_final/`](Notebook_Livrable-Final/modele_final/)                     | Trained model, model card, and model registry from the notebook.                                                                                |
| [`PlatformBackend/`](PlatformBackend/)                                                               | FastAPI application, its own Python dependency list, saved model copy, demo knowledge base, and optional PostgreSQL Compose configuration.      |
| [`HumanForYouAssistant/`](HumanForYouAssistant/)                                                     | React, TypeScript, and Vite frontend.                                                                                                           |
| [`Documentation/`](Documentation/)                                                                   | Written project deliverables and presentation.                                                                                                  |
| [`requirements.txt`](requirements.txt)                                                               | Python environment for the notebook/data-science work. The platform backend has its own [`requirements.txt`](PlatformBackend/requirements.txt). |

For backend-specific setup and API details, see [`PlatformBackend/README.md`](PlatformBackend/README.md). For frontend details, see [`HumanForYouAssistant/README.md`](HumanForYouAssistant/README.md).

## License and responsible use

Original project code, the trained model bundle, and project-authored documentation and demo content are covered by the custom [HumanForYou Responsible-Use Non-Commercial License](LICENSE). It permits only non-commercial uses subject to restrictions including no individual employment scoring or decisions. It is source-available, not an OSI-approved open-source license. Datasets, dependencies, and third-party assets are excluded and may have separate terms; check those terms before using or redistributing them. As custom legal text, it should be reviewed by qualified counsel before publication or enforcement.

## Data and model notes

The source `general_data.csv` contains 4,410 rows, but the notebook identifies them as three copies of 1,470 underlying profiles. It deduplicates profiles and keeps copies together during evaluation to avoid data leakage. The prepared modeling table contains 1,470 profiles.

The selected model is an optimized random forest, saved as a self-contained `.joblib` bundle and copied into the backend. Its documented test-set metrics are:

| Metric            | Test result |
| ----------------- | ----------: |
| ROC-AUC           |       0.762 |
| Average precision |       0.403 |
| Recall            |       0.447 |
| Precision         |       0.375 |
| Alert threshold   |       0.242 |

These are moderate results from a small, generated, one-year dataset; they are not evidence that the model can reliably predict an individual's future. The model card limits its purpose to **collective analysis**. Gender, age, marital status, and employee ID are excluded from model inputs, but that does not eliminate bias or proxy effects. Do not score real employees or use results for hiring, promotion, discipline, termination, or other employment decisions. Review the model card and notebook before interpreting any result.

Treat the source tables as sensitive project data even though the notebook describes the profiles as generated and the IDs as anonymized. Do not publish or upload the data to external services.

## Run the platform on Windows

The API, frontend, and Ollama are separate processes. Start the backend and Ollama before using the chat; the HR model actions do not require Ollama.

### 1. Start the backend

In PowerShell, from the repository root:

```powershell
cd PlatformBackend
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The selected model bundle was saved with Python 3.14.4 and its numerical/modeling dependencies are pinned in the backend requirements.

**Database option A — SQLite (quickest):** do not create a `.env` file. The backend creates `PlatformBackend/data/humanforyou.db` automatically.

**Database option B — PostgreSQL:** copy and edit the example configuration, replacing the demo passwords and JWT secret, then start the database container:

```powershell
Copy-Item .env.example .env
notepad .env
docker compose up -d postgres
```

Docker Desktop and Docker Compose must be installed and running. The Compose file creates a local PostgreSQL 17 database with a persistent Docker volume.

Start the API (keep the virtual environment active):

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 2. Start local chat inference with Ollama

Install Ollama separately, download the configured model, and keep the Ollama service running:

```powershell
ollama pull qwen3.5:9b
```

The backend defaults to `http://127.0.0.1:11434` and `qwen3.5:9b`; both can be changed in `PlatformBackend/.env`. Ollama's model files are large and are intentionally not committed to Git. If Ollama is unavailable, free-form chat reports an error rather than switching to a hosted model.

### 3. Start the frontend

Open a second PowerShell terminal from the repository root:

```powershell
cd HumanForYouAssistant
npm ci
npm run dev
```

Open the local address printed by Vite (normally [http://localhost:5173](http://localhost:5173)). The development frontend connects to the API on port 8000.

### Demo accounts

When `SEED_DEMO_USERS=true` (the local demo default), the backend creates:

| Role  | Email                     | Password        |
| ----- | ------------------------- | --------------- |
| HR    | `hr@humanforyou.local`    | `HrDemo123!`    |
| Sales | `sales@humanforyou.local` | `SalesDemo123!` |
| Admin | `admin@humanforyou.local` | `AdminDemo123!` |

These are presentation-only credentials. Change the secrets before sharing the environment; disable demo seeding and provision named accounts for anything beyond a private local demo.

## Knowledge base and citations

Fictional demo references are included under `PlatformBackend/knowledge/`:

- `shared/`: company overview and material shared across roles.
- `sales/`: fictional product catalog and sales guidance.
- `hr/`: fictional employee handbook.

Add approved material to the matching folder to make it available to the appropriate roles. Supported formats include text, Markdown, CSV, text-based PDF, and DOCX (maximum 15 MB per file). Scanned PDFs need OCR before indexing. Replace the fictional examples with approved content before using the assistant for company-specific information.

## Notebook and deliverables

Install the analysis dependencies from the repository root using [`requirements.txt`](requirements.txt), then open [`Notebook_Livrable-Final/HumanForYou_Final.ipynb`](Notebook_Livrable-Final/HumanForYou_Final.ipynb) in a compatible Jupyter environment. The notebook expects the source files in `CompanyDATA/` and produces prepared data and model outputs under `Notebook_Livrable-Final/`.

The trained-model metadata and feature list are in [`Notebook_Livrable-Final/modele_final/model_card.json`](Notebook_Livrable-Final/modele_final/model_card.json); the candidate-model registry is in [`Notebook_Livrable-Final/modele_final/registre_modeles.csv`](Notebook_Livrable-Final/modele_final/registre_modeles.csv).

Project reports and presentation:

- [`ProjetIA-Groupe2-Livrable1.pdf`](Documentation/ProjetIA-Groupe2-Livrable1.pdf)
- [`ProjetIA-Groupe2-Livrable2.pdf`](Documentation/ProjetIA-Groupe2-Livrable2.pdf)
- [`GROUPE2_HumanForYou-AI_PRES.pptx`](Documentation/GROUPE2_HumanForYou-AI_PRES.pptx)

## Checks

With the backend virtual environment active:

```powershell
python -m unittest discover -s tests -v
```

From `HumanForYouAssistant/`:

```powershell
npm run typecheck
npm run lint
npm run build
```

## Proof-of-concept limitations

- The bundled company reference material is invented demonstration content, not company policy.
- Local chat requires the separately installed Ollama service and model weights.
- The attrition model has moderate performance and is restricted to aggregate/collective exploration; it must not be used to make decisions about individuals.
- The platform is intended for a local presentation proof of concept, not public deployment. A real deployment would require security and privacy review, production secrets, hardened infrastructure, and appropriate organizational approval.
