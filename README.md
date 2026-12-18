# Impact of Screen Time, Work Mode & Lifestyle on Sleep Quality

- **Course:** Programming for Data Science — Term Project
- **Student Name:** Ceyda Senem Yiğit
- **Student ID:** 0515230002

An end-to-end **Streamlit** machine learning web application built on the **ScreenTime vs MentalWellness Survey (2025)** dataset to analyze and classify how daily screen exposure (`screen_time_hours`, `work_screen_hours`, `leisure_screen_hours`), work arrangement (`work_mode`), stress, productivity, and lifestyle habits influence **sleep quality (`sleep_quality_1_5`)**.

---

## Live App URL

- **Streamlit Community Cloud:** `[Add your deployed Streamlit Community Cloud URL here]`

---

## Dataset Description & Source

- **Dataset Name:** ScreenTime vs MentalWellness Survey (2025)
- **Source (Kaggle):** <https://www.kaggle.com/datasets/adharshinikumar/screentime-vs-mentalwellness-survey-2025>
- **Shape:** 400 rows × 16 raw columns (14 active predictors + grouped target after cleaning).
- **Unit of Observation:** Each row represents one individual survey respondent aged 16–60 in 2025.
- **Target Variable (`sleep_quality_1_5` → `Poor / Fair / Good`):**
  - The raw `sleep_quality_1_5` column is a direct self-reported sleep quality rating (`1`: 275, `2`: 94, `3`: 28, `4`: 3, `5`: 0).
  - Because score `4` has only **3 rows (`0.75%`)** and score `5` has **0 rows**, it is grouped into three meaningful classes to ensure valid stratified splitting (`train_test_split(..., stratify=y)`) and 5-fold stratified cross-validation:
    - **`Poor`** (Raw score `1`) → **275 respondents (68.75%)**
    - **`Fair`** (Raw score `2`) → **94 respondents (23.50%)**
    - **`Good`** (Raw score `3–4`) → **31 respondents (7.75%)**

### Key Data Quality & Pre-processing Highlights
1. **Dropping Empty & Identifier Columns:** Removed the completely empty trailing column `Unnamed: 15` (`400/400 NaN`) and non-predictive `user_id`.
2. **Missing Value Audit:** Confirmed `0` missing values remain across all 14 active columns; defensive `SimpleImputer` steps remain active inside the `Pipeline` for unseen inputs.
3. **Screen Time Binning:** Binned `screen_time_hours` into `Low (<6h)`, `Moderate (6-10h)`, and `High (>10h)` exposure tiers.
4. **Leakage-Free Pipeline:** `SimpleImputer` and `OneHotEncoder` live inside `ColumnTransformer` + `Pipeline` and are `fit` strictly on the 80% training split (`X_train`).

---

## Application Structure (6 Tabs)

1. **Tab 1 — Data Overview:** Problem significance, target audience, Kaggle link, data preview, shape, dtypes, `describe()` summary, variable dictionary, and raw vs. grouped target distribution.
2. **Tab 2 — Data Visualization:** Interactive `st.selectbox`-driven **Scatter Plot** (colored by sleep quality class), **Histogram (+ KDE)**, and **Box Plot**, each paired with clear statistical commentary.
3. **Tab 3 — Data Pre-processing:** Correlation heatmap and commentary, before/after summaries of all 5 pre-processing steps (plus sample `X_train` before/after rows), **Scale Check** (explaining why normalization is unnecessary for Random Forest but required for kNN), and leakage-prevention architecture.
4. **Tab 4 — Feature Importance & Selection:** Training-set-only (`X_train, y_train`) Random Forest `feature_importances_` ranked table, horizontal bar chart, and domain interpretation.
5. **Tab 5 — Classification Model:** Stratified 80/20 split (`320 / 80`), `RandomForestClassifier` justification, **Test Accuracy (`81.25%`)**, **Test Error Rate (`18.75%`)**, Confusion Matrix, and Classification Report.
6. **Tab 6 — Make a Prediction:** Interactive `st.form` allowing users to input their own screen time, work mode, sleep, stress, and lifestyle metrics and feed them directly into the trained `Pipeline` to view the predicted class, `predict_proba` probabilities, and model test accuracy/error rate.

---

## How to Run Locally

### 1. Navigate to the Project Directory
Ensure `data/ScreenTime vs MentalWellness.csv` is present:

```bash
cd datascience
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit App
```bash
streamlit run app.py
```

The app will open by default at `http://localhost:8501`.

---

## Repository Structure

```text
datascience/
├── app.py                                   # Main 6-tab Streamlit web application
├── data/
│   └── ScreenTime vs MentalWellness.csv     # Kaggle survey dataset (400 x 16)
├── requirements.txt                         # Python package dependencies
└── README.md                                # Project documentation
```

---

## References

1. **Kumar, A. (2025).** *ScreenTime vs MentalWellness Survey 2025* [Dataset]. Kaggle. Available at: <https://www.kaggle.com/datasets/adharshinikumar/screentime-vs-mentalwellness-survey-2025>
2. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830. <https://scikit-learn.org/>
3. **Streamlit Inc.** *Streamlit Documentation.* <https://docs.streamlit.io/>
4. **Hunter, J. D. (2007).** *Matplotlib: A 2D Graphics Environment.* Computing in Science & Engineering, 9(3), 90–95.
5. **Waskom, M. L. (2021).** *Seaborn: Statistical Data Visualization.* Journal of Open Source Software, 6(60), 3021.

---

## AI Use Statement

In accordance with academic integrity guidelines, a generative AI coding assistant (Google DeepMind Antigravity / Gemini) was used as a support tool during the development of this project:

- **Tool Used:** Google DeepMind Antigravity (Gemini-based coding assistant).
- **Scope of Assistance:**
  - Writing exploratory scripts to inspect `data/ScreenTime vs MentalWellness.csv`, detect the empty `Unnamed: 15` column, and identify the sparse `sleep_quality_1_5` score-4 class (`n = 3`),
  - Structuring the leakage-free `scikit-learn` `ColumnTransformer` + `Pipeline` architecture and benchmarking Random Forest vs. kNN,
  - Implementing the 6-tab Streamlit interface in `app.py`, Matplotlib/Seaborn visualizations (`st.pyplot`), and the Tab 6 interactive prediction form (`st.form`),
  - Drafting and translating project documentation in `README.md`.
- **Human Review & Verification:**
  - Dataset selection, target formulation (`sleep_quality_1_5` grouped into `Poor / Fair / Good`), and research focus were directed by the student.
  - All generated code was executed and verified locally (`streamlit run app.py` and automated `AppTest` checks), and all pre-processing decisions, feature importances, and evaluation metrics were reviewed by the student, who takes full responsibility for the final submission.
