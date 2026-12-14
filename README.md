# HumanForYou

HumanForYou is a project about employee turnover. It brings together HR survey data and badge records to help understand why employees leave and build an assistant that makes these findings easier to use.

The project also includes an interface called **HumanForYou Assistant**. The assistant is meant to help HR teams explore employee data, review factors related to attrition and prepare a clearer view of situations that may need attention. It supports HR decisions; it does not replace the judgment of the people using it.

## What is in this repository

- `CompanyDATA/`: the source CSV files and the badge records archive.
- `English/`: the English data-cleaning notebook and cleaned datasets.
- `Français/`: the same data-cleaning work in French.
- `HumanForYouAssistant/`: a React and TypeScript web interface built with Vite.

The cleaned datasets are available in the `output` folders inside the English and French sections. `hr_full.csv` contains the combined employee data, while `hr_sans_dupli.csv` contains the duplicate-free version used for analysis.

## HumanForYou Assistant

The assistant is the human-facing part of the project. After the data analysis and attrition model are developed, it will present the results in a format that is easier to understand.

Its role will be to:

- show relevant employee and workplace trends;
- highlight factors associated with a higher risk of leaving;
- explain information in a simple and readable way;
- help HR teams prepare follow-up conversations and preventive actions.

The assistant should not use the project to make automatic decisions about an employee. A result can highlight a question worth investigating, but it is not a diagnosis or a final answer.

## Data work

The notebooks currently provide the first step of the project:

- load and match the different source tables by employee ID;
- check duplicates and missing values;
- calculate badge-based indicators such as average work time, overtime, absence days and arrival or departure times;
- merge the HR, survey and badge information;
- produce datasets ready for analysis.

The data covers 4,410 employees and uses `Attrition` as the target. Missing values and missing badge records are kept in mind rather than removed without a clear reason.

## Run the web interface

The interface is currently a starter React application.

```bash
cd HumanForYouAssistant
npm install
npm run dev
```

Open the local address printed by Vite in your browser.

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
