# HumanForYou

HumanForYou is a project about employee turnover. It brings together HR survey data and badge records to help understand why employees leave and build an assistant that makes these findings easier to use.

The project also includes an interface called **HumanForYou Assistant**. It supports role-scoped company chat and lets HR explore fictional attrition scenarios or anonymized cohort patterns. The trained model is restricted to collective analysis and must not be used to score real employees or make employment decisions.

## What is in this repository

- `CompanyDATA/`: the source CSV files and the badge records archive.
- `English/`: the English data-cleaning notebook and cleaned datasets.
- `Français/`: the same data-cleaning work in French.
- `HumanForYouAssistant/`: a React and TypeScript web interface built with Vite.

The cleaned datasets are available in the `output` folders inside the English and French sections. `hr_full.csv` contains the combined employee data, while `hr_sans_dupli.csv` contains the duplicate-free version used for analysis.

## HumanForYou Assistant

The React interface connects to the local FastAPI service in `PlatformBackend`.
Employees can sign in to a role-scoped local AI chat, search approved company
documents with source citations, and reopen their own saved conversations. HR
and admin accounts can invoke the trained model from chat for fictional
scenarios or aggregate-only anonymized cohort analysis.

The attrition model is limited to collective analysis in the project model
card. Chat cohort analysis returns no individual row scores. Fictional scenario
results are not findings about real employees and must not be used to rank,
hire, promote, discipline, or terminate anyone.

See [`PlatformBackend/README.md`](PlatformBackend/README.md) for backend,
PostgreSQL, Ollama, account, and knowledge-document setup. See
[`HumanForYouAssistant/README.md`](HumanForYouAssistant/README.md) for frontend
startup and API connection details.

## Data work

The notebooks currently provide the first step of the project:

- load and match the different source tables by employee ID;
- check duplicates and missing values;
- calculate badge-based indicators such as average work time, overtime, absence days and arrival or departure times;
- merge the HR, survey and badge information;
- produce datasets ready for analysis.

The data covers 4,410 employees and uses `Attrition` as the target. Missing values and missing badge records are kept in mind rather than removed without a clear reason.

## Run the web interface

```bash
cd HumanForYouAssistant
npm install
npm run dev
```

Start the API from `PlatformBackend` as well; Vite proxies local `/api`
requests to `http://127.0.0.1:8000`. Open the local address printed by Vite in
your browser.

To create a production build:

```bash
npm run build
```

## Run the notebooks

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Then open either:

- `English/Data cleaning.ipynb`
- `Français/Nettoyage de donnees.ipynb`

## Privacy and responsible use

The source files contain sensitive employee information. They should only be used in an authorised HR context and should not be shared publicly. Any future deployment should include access control, restricted retention, clear explanations of model results and a review process with HR professionals.
