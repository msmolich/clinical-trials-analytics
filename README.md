# Clinical Trials Analytics & Termination Risk Platform

**Live Demo:** https://clinical-trials-analytics.onrender.com

An end-to-end clinical research data engineering, SQL analytics, and machine learning platform powered by the **ClinicalTrials.gov v2 REST API**. Built to evaluate phase-by-phase trial attrition, Research Triangle Park (NC/RTP) site capacity, multi-year enrollment trends, and pre-launch termination risk.

---

## Architecture & 4-Table SQLite Schema

Trial records are ingested from ClinicalTrials.gov v2 (`https://clinicaltrials.gov/api/v2/studies`) across **Oncology, Neurology, Cardiology, and Immunology**—with a deterministic offline seed fallback for reproducible local/CI runs—and normalized into four relational tables with foreign-key cascading deletes and targeted composite indexes.

```mermaid
erDiagram
    trials ||--o{ trial_conditions : "has"
    trials ||--o{ trial_interventions : "tests"
    trials ||--o{ trial_locations : "conducted_at"

    trials {
        TEXT nct_id PK
        TEXT therapeutic_area
        TEXT brief_title
        TEXT overall_status
        TEXT phase
        TEXT study_type
        INTEGER enrollment_count
        TEXT sponsor_name
        TEXT sponsor_class
        TEXT start_date
        INTEGER start_year
        TEXT completion_date
        INTEGER has_results
    }

    trial_conditions {
        INTEGER id PK
        TEXT nct_id FK
        TEXT condition
    }

    trial_interventions {
        INTEGER id PK
        TEXT nct_id FK
        TEXT intervention_type
        TEXT intervention_name
    }

    trial_locations {
        INTEGER id PK
        TEXT nct_id FK
        TEXT facility
        TEXT city
        TEXT state
        TEXT country
        REAL latitude
        REAL longitude
    }
```

---

## SQL Analytics Highlights (`sql/analytics.sql`)

All analytical views and dashboard tables are driven by named queries in `sql/analytics.sql`:

1. **`phase_attrition_by_sponsor`** — Uses a **Common Table Expression (CTE)** filtered to resolved studies (`COMPLETED`, `TERMINATED`, `WITHDRAWN`) with **`CASE WHEN` conditional aggregation** to compute resolved counts and termination rates across trial phases and sponsor classes (`INDUSTRY` vs. `NIH` / `OTHER`).
2. **`top_sponsors_by_area`** — Combines sponsor aggregation CTEs with **`DENSE_RANK() OVER (PARTITION BY therapeutic_area ORDER BY trial_count DESC, total_enrollment DESC)`** to surface the top 5 sponsors per therapeutic area without tie gaps.
3. **`enrollment_trends_rolling`** — Aggregates annual mean enrollment (`2015–2026`) and applies a **3-year rolling window `AVG(avg_enrollment) OVER (ORDER BY start_year ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)`** to smooth year-to-year cohort volatility.
4. **`nc_rtp_site_leaderboard`** — Joins `trials` and `trial_locations` filtered to North Carolina (`LOWER(state) IN ('north carolina', 'nc')`) to rank Durham, Chapel Hill, Raleigh, RTP, and Winston-Salem research hubs by total trials, active recruiting volume, and cumulative enrollment.

---

## Leak-Free Machine Learning Pipeline (`src/model.py`)

Predicting whether a clinical trial will terminate (`TERMINATED` or `WITHDRAWN` vs. `COMPLETED`) requires strict temporal separation between protocol design attributes known **at trial launch** and post-outcome metadata populated **after resolution**.

### Anti-Leakage Guardrails
- **Allowed Pre-Launch Features (`PRE_LAUNCH_FEATURES`)**:
  `therapeutic_area`, `phase`, `study_type`, `sponsor_class`, `enrollment_count`, `start_year`, `num_sites`, `has_nc_site`, `num_interventions`, `num_conditions`.
- **Explicitly Blocked Leakage Columns (`LEAKAGE_COLUMNS`)**:
  `completion_date`, `has_results`, `overall_status`, and `why_stopped` are excluded at the SQL extraction layer (`ml_training_dataset`) and enforced programmatically via `assert_no_leakage()` before preprocessing or fitting.

### Modeling & Evaluation
- Preprocessing via `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")` for categorical protocol attributes; median `SimpleImputer` + `StandardScaler` for numerical features).
- 5-fold **`StratifiedKFold`** cross-validation (`roc_auc`) and holdout evaluation (`ROC-AUC`, `PR-AUC`, `F1`, `Precision`, `Recall`, `Accuracy`) across:
  - `LogisticRegression(class_weight="balanced")`
  - `RandomForestClassifier(class_weight="balanced")`
  - `HistGradientBoostingClassifier(class_weight="balanced")`

---

## Dashboard Features (`app.py`)

The Streamlit + Plotly dashboard organizes the platform into four interactive tabs:
1. **Overview & Phase Funnel** — Portfolio KPI cards, phase volume distribution, and Industry vs. Academic/Non-Industry termination-rate comparisons.
2. **Trial Explorer & NC/RTP Map** — Multi-facet filtering (Therapeutic Area, Phase, Status, Sponsor Class, NC/RTP Only toggle, keyword search), interactive geographic site map, and direct `ClinicalTrials.gov` study links.
3. **SQL Analytics Lab** — Live query outputs and Plotly charts paired with expandable raw SQL definitions from `sql/analytics.sql`.
4. **Termination Risk Simulator (ML)** — Interactive pre-launch risk scorer, on-demand model training button, and cross-validated model benchmark comparison table.

---

## Quickstart

### 1. Local Python Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Ingest ClinicalTrials.gov data (or add --seed for offline deterministic dataset)
python -m src.etl --db data/clinical_trials.db --max-per-area 250

# Train and benchmark termination risk models
python -m src.model --db data/clinical_trials.db --out artifacts

# Launch dashboard
streamlit run app.py
```

### 2. Docker (Render-Ready)
```bash
docker build -t clinical-trials-analytics .
docker run -p 8501:8501 clinical-trials-analytics
```
Open `http://localhost:8501` in your browser. The container pre-ingests data and trains the model artifact during image build and respects `$PORT` for cloud deployments.

### 3. Google Colab / Jupyter Notebook
Open [`notebooks/clinical_trials_analysis.ipynb`](notebooks/clinical_trials_analysis.ipynb) directly in Google Colab or JupyterLab. No Google Drive mount is required—the notebook fetches live ClinicalTrials.gov v2 studies (with an automatic offline fallback), builds the 4-table SQLite database, executes the analytical SQL queries, and plots ROC curves and phase attrition charts.

### 4. Run Tests
```bash
python -m unittest discover -s tests -v
```
