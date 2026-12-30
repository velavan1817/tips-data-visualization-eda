# Titanic – Exploratory Data Analysis (EDA)

**Project 01 | Python for Data Analytics | InternCircle (Academic Internship Submission)**

## Live Deployment
- **Live GitHub Pages site:** https://vishakan07.github.io/titanic-eda/
- **GitHub repository:** https://github.com/vishakan07/titanic-eda

The Pages site hosts an overview of computed results, the full executed notebook as HTML, the PDF report, all 9 charts, and CSV summaries. It also includes an **interactive data panel**: upload a new Titanic-style CSV, add/edit/delete passenger rows, or download the edited CSV — all statistics, tables, and charts recalculate instantly in the browser. To rebuild the static site locally after regenerating outputs, run `python deploy_site.py`.

**Primary specification:** [`InternCircle_Project_01_Guide.pdf`](InternCircle_Project_01_Guide.pdf) — the original 3-page InternCircle Project 01 learner guide followed by this implementation.

## Project Overview
This project performs a complete Exploratory Data Analysis (EDA) on the Titanic passenger dataset to identify patterns and relationships associated with passenger survival. It uses real dataset calculations (no fabricated statistics) and includes data loading, quality checks, cleaning, feature engineering, statistical analysis, professional visualizations, and a final report.

The project is built to be:
- Beginner-friendly and readable
- Reproducible (script + notebook)
- Suitable for academic internship submission
- Executable locally and in Google Colab

## Problem Statement
Passenger survival on the Titanic was not uniform. The goal is to analyze passenger information and determine how factors such as gender, passenger class, age, family size, and fare were associated with survival outcomes.

## Objectives
- Load and inspect the real Titanic dataset
- Assess data quality (missing values, duplicates, data types)
- Clean the dataset using transparent, justified decisions
- Engineer useful analytical features
- Perform statistical survival analysis using Pandas/NumPy
- Create professional visualizations
- Answer required research questions with actual computed results
- Summarize findings, limitations, and conclusions

## Research Questions (Written Before Looking at the Data)
1. Did women survive more frequently than men?
2. Did ticket class matter for survival?
3. Was age related to survival?

### One-Sentence Answers (Actual Numbers)
1. Women survived at about 74 percent (74.20%) compared with about 19 percent (18.89%) for men.
2. First-class passengers survived at 62.96% compared with 47.28% in 2nd class and 24.24% in 3rd class.
3. Age was associated with survival: Child passengers had the highest survival rate (57.97%) and Senior the lowest (22.73%), an association rather than proof of cause.

Additional exploratory comparisons (family size, travelling alone, fare quartiles) are included in the notebook and reports.

## Technology Stack
- Python 3.10+ (tested with Python 3.13)
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- ReportLab (for PDF report generation)
- Scikit-learn is listed as optional in requirements but **not required/used** for the core EDA

## Dataset Details
- **Primary source:** Seaborn Titanic dataset
- **Load command:**
  ```python
  import seaborn as sns
  df = sns.load_dataset("titanic")
  ```
- **Raw dataset shape (actual):** 891 rows × 15 columns
- **Columns:** `survived, pclass, sex, age, sibsp, parch, fare, embarked, class, who, adult_male, deck, embark_town, alive, alone`

### All 15 Column Meanings
| Column | Meaning |
| --- | --- |
| `survived` | Survival outcome (0 = did not survive, 1 = survived) |
| `pclass` | Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `sex` | Passenger sex (`male` / `female`) |
| `age` | Passenger age in years |
| `sibsp` | Number of siblings/spouses aboard |
| `parch` | Number of parents/children aboard |
| `fare` | Ticket fare paid |
| `embarked` | Port of embarkation code (`C`, `Q`, `S`) |
| `class` | Class label (`First`, `Second`, `Third`) |
| `who` | Person category (`man`, `woman`, `child`) |
| `adult_male` | Whether passenger is an adult male |
| `deck` | Cabin deck (mostly missing; dropped) |
| `embark_town` | Port of embarkation name |
| `alive` | Survival label (`yes` / `no`) |
| `alone` | Whether passenger travelled alone |

### Offline / Local CSV Fallback
If internet access is unavailable, place a local Titanic CSV at:
`data/titanic.csv`

The project code supports local fallback loading.

## Project Architecture
```text
Titanic-EDA/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── Titanic_Exploratory_Data_Analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── data_cleaning.py
│   ├── analysis.py
│   └── visualization.py
│
├── outputs/
│   ├── charts/
│   └── reports/          # incl. submission_summary.md and exported PDF report
│
├── site_assets/          # interactive website source (CSS, JS, HTML template)
├── docs/                 # GitHub Pages site (built by deploy_site.py)
├── InternCircle_Project_01_Guide.pdf
├── README.md
├── requirements.txt
├── main.py
└── deploy_site.py
```

## Analysis Modules (What Was Implemented)
### 1. Data Loading (`src/data_loading.py`)
- Loads Titanic dataset from Seaborn
- Supports local CSV fallback (`data/titanic.csv`)
- Validates non-empty load
- Provides dataset overview, column descriptions, and variable-type identification

### 2. Data Cleaning (`src/data_cleaning.py`)
- Computes missing-value counts and percentages
- Applies documented cleaning strategy:
  1. Fill missing `age` using median of same `pclass` + `sex` group (global median fallback)
  2. Fill missing `embarked` using mode
  3. Drop `deck` due to substantial missingness
  4. Inspect duplicates and document treatment (kept; no unique passenger ID)
  5. Verify cleaned dataset
- Preserves records (no blind row deletion)

### 3. Feature Engineering (`src/analysis.py`)
- Adds:
  - `age_band` via `pd.cut(age, [0, 12, 18, 40, 60, 100], labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"])` — exact PDF specification
  - `family_size` = `sibsp + parch + 1`
  - `is_alone` (`Alone` / `With Family`)
  - `fare_group` (quartile-based bins via `pd.qcut`)
- Preserves original columns

### 4. Statistical Analysis (`src/analysis.py`)
- Uses `groupby()`, `agg()`, `value_counts()`, `mean()`, `median()`, `pd.cut()`, `pivot_table()`
- Produces **sorted** survival summaries by gender, class, age band, family size, alone/family status, and fare group
- Computes actual metrics and the three one-sentence question answers used in notebook/report

### 5. Visualization (`src/visualization.py`)
- Generates and saves 9 high-resolution PNG charts:
  1. Overall survival distribution
  2. Survival rate by gender
  3. Survival rate by class
  4. Age distribution
  5. Age band vs survival
  6. Gender and class comparison
  7. Family size vs survival
  8. Fare distribution
  9. Correlation heatmap

### 6. Pipeline + Report Generation (`main.py`)
- Runs full end-to-end pipeline
- Exports CSV tables to `outputs/reports/`
- Saves charts to `outputs/charts/`
- Generates:
  - `outputs/reports/Titanic_EDA_Final_Report.pdf`
  - `outputs/reports/analysis_summary.md`
  - `outputs/reports/submission_summary.md`

## Actual Results (from executed analysis)
**Dataset (raw):** 891 rows × 15 columns  
**Overall survival rate:** 38.38%

### Mandatory Question Results
- **Women vs Men:** Female **74.20%** vs Male **18.89%** (women survived more frequently)
- **Class survival:** 1st **62.96%**, 2nd **47.28%**, 3rd **24.24%** (1st class highest)
- **Age association (`age_band`):** Child **57.97%**, Teen **42.86%**, Middle-aged **39.06%**, Adult **36.05%**, Senior **22.73%** (highest vs lowest; association, not causation)

### Additional Results
- **Traveling alone vs with family:** Alone **30.35%** vs With family **50.56%**
- **Fare groups:** Lowest fare group `(-0.001, 7.91]` **19.73%** vs Highest fare group `(31.0, 512.329]` **58.11%**

### Data Quality / Cleaning (Actual)
- Missing before cleaning: `age=177`, `embarked=2`, `deck=688` (77.22%)
- Missing after cleaning: `age=0`, `embarked=0`
- `deck` dropped (documented reason: high missingness / limited analytical value)
- Duplicate rows: `107` exact duplicate rows in raw data (`118` after imputation/cleaning, since grouped age medians make some rows identical); inspected and kept with documented rationale
- Cleaned shape: 891 rows × 14 columns

## Installation Instructions
### 1. Prerequisites
- Python 3.10+ installed
- `pip` available

### 2. Install dependencies
From the project root (`Titanic-EDA/`):

```bash
pip install -r requirements.txt
```

**Windows (if `python` launcher is not on PATH):**
```powershell
& "C:\Users\<your-user>\AppData\Local\Programs\Python\Python313\python.exe" -m pip install -r requirements.txt
```

## Execution Instructions

### Option A: Run the full automated pipeline (script)
From the project root:

```bash
python main.py
```

This will:
- load the dataset
- clean and analyze data
- generate charts in `outputs/charts/`
- generate CSV/PDF/summary reports in `outputs/reports/`

### Option B: Run the Jupyter Notebook (local)
1. Install dependencies (`pip install -r requirements.txt`)
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open:
   `notebooks/Titanic_Exploratory_Data_Analysis.ipynb`
4. Run all cells in order (`Kernel` / `Run` menu -> Run All)

### Option C: Run in Google Colab (recommended for submission/demo)
1. Open Google Colab: https://colab.research.google.com/
2. Upload `notebooks/Titanic_Exploratory_Data_Analysis.ipynb`
3. (Optional but recommended) If you want local fallback mode, upload a Titanic CSV to `data/titanic.csv` in the Colab session (or adjust the path)
4. Ensure internet access is enabled (Colab usually has it) so Seaborn can load the Titanic dataset
5. Run all cells: **Runtime > Run all**

The notebook is self-contained and includes all required sections, analysis, charts, and conclusions.

## Validation Performed (Actual)
The following checks were actually executed in this workspace:

- **Dependency/import check:** Passed (`pandas, numpy, matplotlib, seaborn, sklearn, nbformat, nbclient, reportlab` importable in the project Python environment)
- **Pipeline execution (`main.py`):** Passed (completed successfully)
- **Chart generation:** Passed (9 PNG charts generated in `outputs/charts/`)
- **Report generation:** Passed (`Titanic_EDA_Final_Report.pdf` and CSV summaries generated)
- **Notebook execution:** Passed (executed end-to-end via `jupyter nbconvert --execute` with **0 error outputs**; 86 cells)
- **Notebook HTML export:** Passed (`notebooks/Titanic_Exploratory_Data_Analysis.html` generated with embedded images)
- **Basic data validation checks:** Passed
  - Dataset shape loaded: `(891, 15)`
  - Survival rates within 0–100%: `True`
  - `deck` removed after cleaning: `True`
  - Missing `age` after cleaning: `0`
  - Missing `embarked` after cleaning: `0`
  - `age_band` created with `pd.cut` bins `[0, 12, 18, 40, 60, 100]` and PDF labels
  - Grouped survival tables sorted by survival rate: `True`

## Sample Visualizations
Generated charts (in `outputs/charts/`):
- `01_overall_survival_distribution.png`
- `02_survival_rate_by_gender.png`
- `03_survival_rate_by_class.png`
- `04_age_distribution.png`
- `05_age_band_vs_survival.png`
- `06_gender_class_survival.png`
- `07_family_size_vs_survival.png`
- `08_fare_distribution.png`
- `09_correlation_heatmap.png`

## Major Findings (Evidence-Based)
1. **Gender was strongly associated with survival:** females survived at 74.20% vs males at 18.89%.
2. **Passenger class was strongly associated with survival:** 1st class 62.96% > 2nd 47.28% > 3rd 24.24%.
3. **Age showed association with survival:** children had the highest grouped survival rate (57.97%), while seniors were lower (22.73%).
4. **Family context mattered:** passengers with family (50.56%) survived more often than those traveling alone (30.35%).
5. **Fare showed association with survival:** highest fare quartile (58.11%) outperformed lowest fare quartile (19.73%).

## Limitations
- Historical dataset with possible biases and incomplete records
- Missing values required imputation (assumptions documented)
- No unique passenger ID, so duplicate rows cannot be proven erroneous
- Some groups have small sample sizes (e.g., seniors / large families)
- Results show **associations, not causation**

## Conclusion
This project delivers a complete, reproducible Titanic EDA workflow using Python data-analysis tools. The analysis confirms strong survival differences by gender and passenger class, with additional associations across age, family size, and fare. The project demonstrates practical skills in data loading, cleaning, feature engineering, grouped statistical analysis, visualization, and evidence-based reporting.

## How to Upload This Project to GitHub
1. Create a new GitHub repository (e.g., `titanic-eda-internship`).
2. On your local machine, open a terminal in the project folder (`Titanic-EDA/`).
3. Initialize git (if not already initialized):
   ```bash
   git init
   ```
4. Add files and commit:
   ```bash
   git add .
   git commit -m "Add Titanic EDA internship project"
   ```
5. Add your GitHub repo as remote and push:
   ```bash
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```
6. Verify on GitHub that the notebook, source code, charts, report, and README are visible.

## InternCircle Submission Instructions (Practical)
1. Submit a **link** from the **My Tasks** page of your InternCircle dashboard. Use one of:
   - GitHub repository: https://github.com/vishakan07/titanic-eda
   - Live GitHub Pages site: https://vishakan07.github.io/titanic-eda/
   - Exported notebook HTML: https://vishakan07.github.io/titanic-eda/Titanic_Exploratory_Data_Analysis.html
   - Google Colab (upload `notebooks/Titanic_Exploratory_Data_Analysis.ipynb` and turn sharing on)
2. Paste the **short written summary of your three findings** (copy from `outputs/reports/submission_summary.md`):
   1. Women survived at about 74 percent (74.20%) compared with about 19 percent (18.89%) for men.
   2. First-class passengers survived at 62.96% compared with 47.28% in 2nd class and 24.24% in 3rd class.
   3. Age was associated with survival: Child passengers had the highest survival rate (57.97%) and Senior the lowest (22.73%), an association rather than proof of cause.
3. Checklist from the PDF guide (all satisfied):
   - Three clear questions written at the start of the notebook
   - Missing values handled with written reasons (`age` -> group median, `deck` dropped, `embarked` -> mode)
   - Duplicate rows checked and types verified
   - Sorted `groupby` survival comparisons for at least three factors, with `pd.cut` age bands
   - One-sentence numeric answer for each question
   - Notebook runs top-to-bottom without errors (restart & run all) and is exported to HTML
4. Included files: `notebooks/Titanic_Exploratory_Data_Analysis.ipynb`, `notebooks/Titanic_Exploratory_Data_Analysis.html`, `src/`, `outputs/charts/` (9 charts), `outputs/reports/` (PDF report, CSV tables, `submission_summary.md`), `README.md`, `requirements.txt`, and `InternCircle_Project_01_Guide.pdf`.
