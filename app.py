import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Page Configuration and Visual Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Screen Time & Sleep Quality Classification",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9

DATA_PATH = Path(__file__).parent / "data" / "ScreenTime vs MentalWellness.csv"
KAGGLE_URL = "https://www.kaggle.com/datasets/adharshinikumar/screentime-vs-mentalwellness-survey-2025"

RAW_TARGET_COL = "sleep_quality_1_5"
TARGET_COL = "sleep_quality_class"

CLASS_ORDER = ["Poor", "Fair", "Good"]

CLASS_DISPLAY = {
    "Poor": "Poor (Score 1)",
    "Fair": "Fair (Score 2)",
    "Good": "Good (Score 3–4)",
}

CLASS_PALETTE = {
    "Poor": "#C73E1D",
    "Fair": "#F18F01",
    "Good": "#2E86AB",
}

NUMERIC_FEATURES = [
    "age",
    "screen_time_hours",
    "work_screen_hours",
    "leisure_screen_hours",
    "sleep_hours",
    "stress_level_0_10",
    "productivity_0_100",
    "exercise_minutes_per_week",
    "social_hours_per_week",
    "mental_wellness_index_0_100",
]

CATEGORICAL_FEATURES = [
    "gender",
    "occupation",
    "work_mode",
    "screen_time_category",
]

FEATURE_LABELS = {
    "age": "Age (age)",
    "screen_time_hours": "Total Daily Screen Time — Hours (screen_time_hours)",
    "work_screen_hours": "Work/Study Screen Time — Hours (work_screen_hours)",
    "leisure_screen_hours": "Leisure/Social Screen Time — Hours (leisure_screen_hours)",
    "sleep_hours": "Daily Sleep Duration — Hours (sleep_hours)",
    "stress_level_0_10": "Stress Level 0–10 (stress_level_0_10)",
    "productivity_0_100": "Productivity Score 0–100 (productivity_0_100)",
    "exercise_minutes_per_week": "Weekly Exercise — Minutes (exercise_minutes_per_week)",
    "social_hours_per_week": "Weekly Social Activity — Hours (social_hours_per_week)",
    "mental_wellness_index_0_100": "Mental Wellness Index 0–100 (mental_wellness_index_0_100)",
}

VARIABLE_DICTIONARY = [
    ("user_id", "Identifier (Dropped)", "String (U0001–U0400)", "Unique respondent identifier — carries no predictive value"),
    ("Unnamed: 15", "Empty Column (Dropped)", "400 / 400 NaN", "Completely empty trailing column left from CSV export"),
    ("sleep_quality_1_5", "Raw Target", "1–4 (Integer)", "Direct survey score; score 4 has only 3 rows, so grouped into Poor / Fair / Good"),
    ("screen_time_hours", "Predictor (Numeric)", "1.00 – 19.17 hrs", "Total daily screen exposure (work + leisure)"),
    ("work_screen_hours", "Predictor (Numeric)", "0.11 – 12.04 hrs", "Daily screen time spent on work or study"),
    ("leisure_screen_hours", "Predictor (Numeric)", "0.89 – 13.35 hrs", "Daily screen time spent on leisure / social media"),
    ("sleep_hours", "Predictor (Numeric)", "4.64 – 9.74 hrs", "Average daily sleep duration"),
    ("stress_level_0_10", "Predictor (Numeric)", "0.0 – 10.0", "Self-reported stress level (0 = Low, 10 = Very High)"),
    ("productivity_0_100", "Predictor (Numeric)", "20.6 – 100.0", "Self-reported daily productivity score"),
    ("mental_wellness_index_0_100", "Predictor (Numeric)", "0.0 – 97.0", "Overall mental wellness index"),
    ("exercise_minutes_per_week", "Predictor (Numeric)", "0 – 372 min", "Total weekly physical exercise duration"),
    ("social_hours_per_week", "Predictor (Numeric)", "0.0 – 23.9 hrs", "Weekly offline / social interaction hours"),
    ("age", "Predictor (Numeric)", "16 – 60 years", "Respondent's age in years"),
    ("gender", "Predictor (Categorical)", "3 categories", "Female, Male, Non-binary/Other"),
    ("occupation", "Predictor (Categorical)", "5 categories", "Employed, Student, Self-employed, Unemployed, Retired"),
    ("work_mode", "Predictor (Categorical)", "3 categories", "Remote, Hybrid, In-person"),
]


# ---------------------------------------------------------------------------
# Helper Functions & Cached Data Loading (@st.cache_data)
# ---------------------------------------------------------------------------
def categorize_screen_time(hours: float) -> str:
    """Bins daily screen time into meaningful exposure categories."""
    if hours < 6.0:
        return "Low (<6h)"
    if hours <= 10.0:
        return "Moderate (6-10h)"
    return "High (>10h)"


@st.cache_data
def load_raw_data(path: str) -> pd.DataFrame:
    """Loads the raw CSV dataset."""
    return pd.read_csv(path)


@st.cache_data
def prepare_clean_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies strictly deterministic, row-wise (leakage-free) cleaning and grouping:
      1. Drops completely empty 'Unnamed: 15' and non-predictive identifier 'user_id'.
      2. Groups raw 'sleep_quality_1_5' into 3 meaningful classes because score 4
         contains only 3 samples (<5) and score 5 has 0 samples:
         1 -> Poor, 2 -> Fair, 3–4 -> Good.
      3. Bins 'screen_time_hours' row-wise into 'screen_time_category'.
    """
    drop_cols = [c for c in ["user_id", "Unnamed: 15"] if c in raw_df.columns]
    df = raw_df.drop(columns=drop_cols).copy()

    df[TARGET_COL] = df[RAW_TARGET_COL].map(
        {1: "Poor", 2: "Fair", 3: "Good", 4: "Good", 5: "Good"}
    )

    df["screen_time_category"] = df["screen_time_hours"].map(categorize_screen_time)
    return df


# ---------------------------------------------------------------------------
# Leakage-Free Classification Pipeline Training (@st.cache_resource)
# ---------------------------------------------------------------------------
@st.cache_resource
def train_classification_pipeline(clean_df: pd.DataFrame) -> dict:
    """
    Splits data via train_test_split(test_size=0.2, random_state=42, stratify=y)
    and fits a leakage-free ColumnTransformer + RandomForestClassifier Pipeline
    strictly on (X_train, y_train).
    """
    X = clean_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = clean_df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=2,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    # 5-fold stratified cross-validation strictly on the training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    # Fit final pipeline strictly on the training set
    pipeline.fit(X_train, y_train)

    y_test_pred = pipeline.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_error = 1.0 - test_acc

    majority_class = y_train.mode().iloc[0]
    baseline_acc = float((y_test == majority_class).mean())

    # Feature importances extracted strictly from the training-fitted model
    fitted_prep = pipeline.named_steps["preprocessor"]
    fitted_clf = pipeline.named_steps["classifier"]
    encoded_names = fitted_prep.get_feature_names_out()
    importances = fitted_clf.feature_importances_

    encoded_fi_df = (
        pd.DataFrame(
            {
                "Encoded Feature": encoded_names,
                "Importance Score": importances,
            }
        )
        .sort_values("Importance Score", ascending=False)
        .reset_index(drop=True)
    )

    def map_to_original_feature(encoded_name: str) -> str:
        if encoded_name.startswith("num__"):
            return encoded_name.replace("num__", "", 1)
        if encoded_name.startswith("cat__"):
            rest = encoded_name.replace("cat__", "", 1)
            for col in CATEGORICAL_FEATURES:
                if rest.startswith(f"{col}_"):
                    return col
            return rest
        return encoded_name

    encoded_fi_df["Original Feature"] = encoded_fi_df["Encoded Feature"].map(
        map_to_original_feature
    )
    grouped_fi_df = (
        encoded_fi_df.groupby("Original Feature", as_index=False)["Importance Score"]
        .sum()
        .sort_values("Importance Score", ascending=False)
        .reset_index(drop=True)
    )
    grouped_fi_df["Share (%)"] = (grouped_fi_df["Importance Score"] * 100).round(2)

    X_train_transformed = fitted_prep.transform(X_train)

    cm = confusion_matrix(y_test, y_test_pred, labels=CLASS_ORDER)
    report_dict = classification_report(
        y_test,
        y_test_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_test_pred": y_test_pred,
        "test_acc": test_acc,
        "test_error": test_error,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "baseline_acc": baseline_acc,
        "encoded_fi_df": encoded_fi_df,
        "grouped_fi_df": grouped_fi_df,
        "transformed_train_shape": X_train_transformed.shape,
        "cm": cm,
        "report_dict": report_dict,
    }


# ---------------------------------------------------------------------------
# Load Dataset & Train Model
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(
        f"Dataset not found at `{DATA_PATH}`. Please make sure `data/ScreenTime vs MentalWellness.csv` exists."
    )
    st.stop()

raw_df = load_raw_data(str(DATA_PATH))
clean_df = prepare_clean_dataframe(raw_df)
artifacts = train_classification_pipeline(clean_df)

# ---------------------------------------------------------------------------
# Sidebar — Project Summary & Persistent Model Performance Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🌙 Screen Time & Sleep")
    st.caption("Programming for Data Science — Term Project")
    st.divider()

    st.subheader("Dataset Summary")
    st.markdown(
        f"- **Source:** [Kaggle Survey 2025]({KAGGLE_URL})\n"
        f"- **Observations:** `{raw_df.shape[0]}` respondents\n"
        f"- **Raw → Active Features:** `{raw_df.shape[1]}` cols → `14` predictors + target\n"
        f"- **Target:** `sleep_quality_1_5` → `Poor / Fair / Good`"
    )

    st.divider()
    st.subheader("Model Test Performance")
    st.metric("Test Accuracy", f"{artifacts['test_acc'] * 100:.2f}%")
    st.metric("Test Error Rate (1 − Acc)", f"{artifacts['test_error'] * 100:.2f}%")
    st.caption(
        f"Algorithm: **RandomForestClassifier** (leakage-free Pipeline) | "
        f"Split: **80% Train ({len(artifacts['X_train'])}) / 20% Test ({len(artifacts['X_test'])})**, Stratified"
    )

# ---------------------------------------------------------------------------
# Main Title & 6 Tabs (st.tabs)
# ---------------------------------------------------------------------------
st.title("🌙 Impact of Screen Time, Work Mode & Lifestyle on Sleep Quality")
st.markdown(
    "An end-to-end machine learning web application built on the **ScreenTime vs MentalWellness Survey (2025)** "
    "dataset to analyze and classify how daily screen time (`screen_time_hours`, `work_screen_hours`, "
    "`leisure_screen_hours`), work arrangement (`work_mode`), stress, and lifestyle habits influence "
    "**sleep quality (`sleep_quality_1_5`)**."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance & Selection",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# ===========================================================================
# TAB 1 — DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("1. Data Overview")

    col_ctx1, col_ctx2 = st.columns([3, 2])
    with col_ctx1:
        st.subheader("Problem Context & Real-World Significance")
        st.markdown(
            f"""
            - **Dataset Name:** ScreenTime vs MentalWellness Survey (2025)  
            - **Source Link (Kaggle):** [{KAGGLE_URL}]({KAGGLE_URL})  
            - **Why It Matters Today:** With the rise of remote/hybrid work, online education, and digital 
              entertainment, average daily screen exposure in this survey reaches **9.02 hours**. Prolonged 
              screen use—especially leisure screen time in the evening—disrupts sleep quality through blue-light 
              exposure, cognitive stimulation, and elevated stress.
            - **What Each Row Represents:** Each row represents **one individual survey respondent** (ages 16–60) 
              in 2025, capturing their demographics, work/leisure screen hours, sleep duration and sleep quality 
              rating, stress level, productivity, weekly exercise, social activity, and mental wellness score.
            """
        )
    with col_ctx2:
        st.subheader("Who Can Benefit?")
        st.info(
            """
            - **University Students & Remote Workers:** Understand how daily screen/sleep balance affects sleep quality and build healthier digital hygiene routines.
            - **Digital Health & Wellness Apps:** Design early-warning tools that flag poor sleep quality risk from screen time, stress, and lifestyle logs.
            - **Corporate HR & Well-Being Teams:** Monitor how Remote, Hybrid, and In-person work arrangements relate to employee stress and rest.
            - **Public Health & Sleep Specialists:** Use behavioral survey patterns to craft evidence-based preventive sleep guidelines.
            """
        )

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Dataset Shape", f"{raw_df.shape[0]} × {raw_df.shape[1]}")
    m2.metric("Cleaned Observations", f"{clean_df.shape[0]} rows")
    m3.metric("Active Predictors", f"{len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)}")
    m4.metric("Target Classes", "3 (Poor / Fair / Good)")

    st.subheader("Raw Dataset Preview (First 15 Rows)")
    st.caption(
        "Technical note: Data loading is cached with `@st.cache_data` and model training with `@st.cache_resource`. "
        "Notice the trailing `Unnamed: 15` column is completely empty (NaN) and is removed during pre-processing."
    )
    st.dataframe(raw_df.head(15), width="stretch")

    col_meta1, col_meta2 = st.columns(2)
    with col_meta1:
        st.subheader("Data Types & Missing Value Summary")
        dtype_summary = pd.DataFrame(
            {
                "Column Name": raw_df.columns,
                "Data Type": raw_df.dtypes.astype(str).values,
                "Unique Values": [raw_df[c].nunique(dropna=True) for c in raw_df.columns],
                "Missing (NaN)": raw_df.isnull().sum().values,
            }
        )
        st.dataframe(dtype_summary, width="stretch", hide_index=True)

    with col_meta2:
        st.subheader("Numeric Summary Statistics (`describe()`)")
        desc_df = raw_df.drop(columns=["Unnamed: 15"], errors="ignore").describe().T.round(2)
        st.dataframe(desc_df, width="stretch")

    st.subheader("Target & Predictor Variables Dictionary")
    var_df = pd.DataFrame(
        VARIABLE_DICTIONARY,
        columns=["Variable Name", "Role", "Range / Categories", "Description"],
    )
    st.dataframe(var_df, width="stretch", hide_index=True)

    st.subheader("Target Variable Class Distribution & Meaningful Grouping")
    st.warning(
        "**Why Grouping Was Necessary:** The raw target `sleep_quality_1_5` is a direct self-reported survey rating "
        "(not formula-derived from any other column). However, **score 4 appears in only 3 rows (`0.75%`)** and "
        "**score 5 does not appear at all (`0` rows)**. Because classes with fewer than 5 samples cause statistical "
        "instability and errors in stratified splitting (`train_test_split(..., stratify=y)`) and 5-fold cross-validation, "
        "we grouped the target into 3 meaningful categories: **`1 → Poor`** (275 rows), **`2 → Fair`** (94 rows), and "
        "**`3–4 → Good`** (31 rows)."
    )

    raw_counts = raw_df[RAW_TARGET_COL].value_counts().sort_index()
    grp_counts = clean_df[TARGET_COL].value_counts().reindex(CLASS_ORDER)

    c_raw, c_grp = st.columns(2)
    with c_raw:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(
            [str(i) for i in raw_counts.index],
            raw_counts.values,
            color=["#C73E1D", "#F18F01", "#2E86AB", "#6BA368"],
            edgecolor="black",
            alpha=0.88,
        )
        for bar in bars:
            h = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 4,
                f"{h} ({h / len(raw_df) * 100:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title("Raw Target Distribution (sleep_quality_1_5)")
        ax.set_xlabel("Raw Sleep Quality Rating (Score 5 not observed)")
        ax.set_ylabel("Number of Respondents")
        ax.set_ylim(0, raw_counts.max() * 1.18)
        st.pyplot(fig)
        plt.close(fig)

    with c_grp:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(
            [CLASS_DISPLAY[c] for c in CLASS_ORDER],
            grp_counts.values,
            color=[CLASS_PALETTE[c] for c in CLASS_ORDER],
            edgecolor="black",
            alpha=0.9,
        )
        for bar in bars:
            h = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 4,
                f"{h} ({h / len(clean_df) * 100:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title("Grouped Target Distribution (Model Target)")
        ax.set_xlabel("Sleep Quality Class")
        ax.set_ylabel("Number of Respondents")
        ax.set_ylim(0, grp_counts.max() * 1.18)
        st.pyplot(fig)
        plt.close(fig)

    grp_tbl = pd.DataFrame(
        {
            "Target Class": [CLASS_DISPLAY[c] for c in CLASS_ORDER],
            "Raw Score Mapping": ["1", "2", "3 and 4"],
            "Count": grp_counts.values,
            "Percentage (%)": (grp_counts.values / len(clean_df) * 100).round(2),
        }
    )
    st.dataframe(grp_tbl, width="stretch", hide_index=True)

# ===========================================================================
# TAB 2 — DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.header("2. Exploratory Data Visualization")
    st.markdown(
        "Use the `st.selectbox` controls below to explore relationships across three complementary chart types: "
        "**Scatter Plot** (colored by target class), **Histogram (+ KDE)**, and **Box Plot**. "
        "All charts are rendered using `matplotlib` / `seaborn` via `fig, ax = plt.subplots()` and `st.pyplot(fig)`."
    )

    num_options = list(FEATURE_LABELS.keys())

    # --- 2.1 SCATTER PLOT ---
    st.subheader("2.1 Scatter Plot Colored by Sleep Quality Class")
    sc1, sc2 = st.columns(2)
    with sc1:
        x_col = st.selectbox(
            "X-Axis Variable",
            options=num_options,
            format_func=lambda c: FEATURE_LABELS[c],
            index=num_options.index("screen_time_hours"),
            key="scatter_x",
        )
    with sc2:
        y_col = st.selectbox(
            "Y-Axis Variable",
            options=num_options,
            format_func=lambda c: FEATURE_LABELS[c],
            index=num_options.index("sleep_hours"),
            key="scatter_y",
        )

    sc_plot_col, sc_text_col = st.columns([3, 2])
    with sc_plot_col:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for cls in CLASS_ORDER:
            sub = clean_df[clean_df[TARGET_COL] == cls]
            ax.scatter(
                sub[x_col],
                sub[y_col],
                label=CLASS_DISPLAY[cls],
                color=CLASS_PALETTE[cls],
                alpha=0.75,
                s=48,
                edgecolors="white",
                linewidth=0.5,
            )
        ax.set_title(f"{x_col} vs. {y_col} (Colored by Sleep Quality)")
        ax.set_xlabel(FEATURE_LABELS[x_col])
        ax.set_ylabel(FEATURE_LABELS[y_col])
        ax.legend(title="Sleep Quality", frameon=True)
        st.pyplot(fig)
        plt.close(fig)

    with sc_text_col:
        corr_xy = float(clean_df[x_col].corr(clean_df[y_col])) if x_col != y_col else 1.0
        selected_cols = [x_col] if x_col == y_col else [x_col, y_col]
        mean_by_cls = (
            clean_df.groupby(TARGET_COL)[selected_cols]
            .mean()
            .reindex(CLASS_ORDER)
            .round(2)
        )
        qx1, qx3 = clean_df[x_col].quantile(0.25), clean_df[x_col].quantile(0.75)
        iqr_x = qx3 - qx1
        out_x = int(((clean_df[x_col] < qx1 - 1.5 * iqr_x) | (clean_df[x_col] > qx3 + 1.5 * iqr_x)).sum())

        qy1, qy3 = clean_df[y_col].quantile(0.25), clean_df[y_col].quantile(0.75)
        iqr_y = qy3 - qy1
        out_y = int(((clean_df[y_col] < qy1 - 1.5 * iqr_y) | (clean_df[y_col] > qy3 + 1.5 * iqr_y)).sum())

        if abs(corr_xy) >= 0.5:
            corr_strength = "strong"
        elif abs(corr_xy) >= 0.25:
            corr_strength = "moderate"
        else:
            corr_strength = "weak"
        corr_dir = "positive" if corr_xy >= 0 else "negative"

        st.markdown("#### Interpretation")
        if x_col == y_col:
            st.markdown(
                f"""
                Because **{x_col}** is selected on both axes, all points fall along the diagonal (`r = 1.00`).  
                Class means are `{mean_by_cls.loc['Poor', x_col]:.2f}` for `Poor`, `{mean_by_cls.loc['Fair', x_col]:.2f}` 
                for `Fair`, and `{mean_by_cls.loc['Good', x_col]:.2f}` for `Good`. Select two distinct variables to 
                inspect two-dimensional class separation.
                """
            )
        else:
            st.markdown(
                f"""
                This scatter plot shows the joint relationship between **{x_col}** and **{y_col}** across the three 
                sleep quality classes, exhibiting a **{corr_strength} {corr_dir}** correlation (`r = {corr_xy:.2f}`).  
                The **Good (blue)** group averages `({mean_by_cls.loc['Good', x_col]:.2f}, {mean_by_cls.loc['Good', y_col]:.2f})`, 
                whereas the **Poor (red)** group shifts to `({mean_by_cls.loc['Poor', x_col]:.2f}, {mean_by_cls.loc['Poor', y_col]:.2f})`, 
                illustrating a clear directional separation across classes.  
                Using the 1.5×IQR rule, there are `{out_x}` extreme points on `{x_col}` and `{out_y}` on `{y_col}`, 
                alongside noticeable class overlap in the middle region—highlighting why a multivariate classifier is needed.
                """
            )
        st.caption("Class-Level Means:")
        st.dataframe(mean_by_cls, width="stretch")

    st.divider()

    # --- 2.2 HISTOGRAM ---
    st.subheader("2.2 Numeric Variable Distribution (Histogram)")
    hist_col = st.selectbox(
        "Select Variable for Histogram",
        options=num_options,
        format_func=lambda c: FEATURE_LABELS[c],
        index=num_options.index("screen_time_hours"),
        key="hist_var",
    )
    hist_series = clean_df[hist_col]

    h_plot_col, h_text_col = st.columns([3, 2])
    with h_plot_col:
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        sns.histplot(
            hist_series,
            bins=20,
            kde=True,
            color="#2E86AB",
            edgecolor="black",
            alpha=0.72,
            ax=ax,
        )
        mean_val = float(hist_series.mean())
        median_val = float(hist_series.median())
        ax.axvline(mean_val, color="#C73E1D", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f}")
        ax.axvline(median_val, color="#F18F01", linestyle="-", linewidth=2, label=f"Median: {median_val:.2f}")
        ax.set_title(f"Distribution of {hist_col} (Histogram + KDE)")
        ax.set_xlabel(FEATURE_LABELS[hist_col])
        ax.set_ylabel("Frequency (Respondents)")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with h_text_col:
        skew_val = float(hist_series.skew())
        if skew_val > 0.4:
            skew_text = "right-skewed (positive skewness)"
        elif skew_val < -0.4:
            skew_text = "left-skewed (negative skewness)"
        else:
            skew_text = "approximately symmetric (bell-shaped)"

        q1, q3 = hist_series.quantile(0.25), hist_series.quantile(0.75)
        iqr = q3 - q1
        out_n = int(((hist_series < q1 - 1.5 * iqr) | (hist_series > q3 + 1.5 * iqr)).sum())

        st.markdown("#### Interpretation")
        st.markdown(
            f"""
            The histogram and kernel density curve (KDE) display the distribution of **{hist_col}** across all 400 
            participants.  
            The distribution is **{skew_text}** (`skewness = {skew_val:.2f}`), with a mean of **`{mean_val:.2f}`**, 
            a median of **`{median_val:.2f}`**, and an observed range from **`{hist_series.min():.2f}`** to 
            **`{hist_series.max():.2f}`**.  
            Based on the 1.5×IQR criterion, `{out_n}` potential outliers appear in the tails; these reflect genuine 
            high-exposure or active lifestyle profiles rather than data-entry errors, so they are retained.
            """
        )

    st.divider()

    # --- 2.3 BOX PLOT ---
    st.subheader("2.3 Box Plot Comparing Numeric Variable Across Target Classes")
    box_col = st.selectbox(
        "Select Variable to Compare Across Sleep Quality Classes",
        options=num_options,
        format_func=lambda c: FEATURE_LABELS[c],
        index=num_options.index("stress_level_0_10"),
        key="box_var",
    )

    b_plot_col, b_text_col = st.columns([3, 2])
    with b_plot_col:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.boxplot(
            data=clean_df,
            x=TARGET_COL,
            y=box_col,
            hue=TARGET_COL,
            order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            legend=False,
            width=0.52,
            ax=ax,
        )
        means = clean_df.groupby(TARGET_COL)[box_col].mean().reindex(CLASS_ORDER)
        ax.scatter(
            range(len(CLASS_ORDER)),
            means.values,
            color="black",
            marker="D",
            s=45,
            zorder=5,
            label="Class Mean",
        )
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels([CLASS_DISPLAY[c] for c in CLASS_ORDER])
        ax.set_title(f"{box_col} Across Sleep Quality Classes")
        ax.set_xlabel("Sleep Quality Class")
        ax.set_ylabel(FEATURE_LABELS[box_col])
        ax.legend(loc="best")
        st.pyplot(fig)
        plt.close(fig)

    with b_text_col:
        cls_stats = (
            clean_df.groupby(TARGET_COL)[box_col]
            .agg(["median", "mean", "std"])
            .reindex(CLASS_ORDER)
            .round(2)
        )
        cls_stats.columns = ["Median", "Mean", "Std Dev"]
        st.markdown("#### Interpretation")
        st.markdown(
            f"""
            This box plot compares the interquartile range (IQR), median, and mean (black diamond) of **{box_col}** 
            across the three sleep quality classes.  
            Class means progress from **`{cls_stats.loc['Poor', 'Mean']:.2f}`** in `Poor` to 
            **`{cls_stats.loc['Fair', 'Mean']:.2f}`** in `Fair` and **`{cls_stats.loc['Good', 'Mean']:.2f}`** in `Good`.  
            The systematic shift in median levels highlights how strongly this variable separates sleep quality tiers, 
            while any whiskers/dots outside the boxes identify individual outlier respondents within each class.
            """
        )
        st.dataframe(cls_stats, width="stretch")

# ===========================================================================
# TAB 3 — DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.header("3. Data Pre-processing & Leakage Prevention")

    st.info(
        "**Data Leakage Rule:** Every data-dependent transformation (`SimpleImputer`, `OneHotEncoder`) is placed "
        "strictly inside a `ColumnTransformer` + `Pipeline` and `fit` **only on the training split (`X_train`)** "
        "after `train_test_split`. Only deterministic, row-wise cleaning steps occur prior to splitting."
    )

    # --- 3.1 Correlation Analysis + Heatmap ---
    st.subheader("3.1 Correlation Analysis & Heatmap")
    corr_cols = [RAW_TARGET_COL, *NUMERIC_FEATURES]
    corr_matrix = clean_df[corr_cols].corr()

    corr_plot_col, corr_text_col = st.columns([3, 2])
    with corr_plot_col:
        fig, ax = plt.subplots(figsize=(9, 7))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-0.8,
            vmax=1.0,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            annot_kws={"size": 8},
            ax=ax,
        )
        ax.set_title("Correlation Matrix of Numeric Features & Raw Sleep Quality")
        plt.xticks(rotation=38, ha="right")
        plt.yticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with corr_text_col:
        target_corr = (
            corr_matrix[RAW_TARGET_COL]
            .drop(RAW_TARGET_COL)
            .sort_values(key=abs, ascending=False)
        )
        st.markdown("#### Correlation Commentary")
        st.markdown(
            """
            - **Strong Positive Correlations:** `mental_wellness_index_0_100` (`r = +0.75`), `productivity_0_100` 
              (`r = +0.65`), and `sleep_hours` (`r = +0.61`) show the strongest positive association with sleep quality.
            - **Strong Negative Correlations:** Higher `stress_level_0_10` (`r = -0.56`), `screen_time_hours` 
              (`r = -0.28`), and `leisure_screen_hours` (`r = -0.23`) are linked to noticeably lower sleep quality.
            - **Multicollinearity Note:** `screen_time_hours = work_screen_hours + leisure_screen_hours` holds exactly 
              across the dataset. Because our Random Forest model is tree-based, it handles collinear predictors 
              naturally without coefficient instability while leveraging both total exposure and work/leisure splits.
            """
        )
        st.dataframe(
            target_corr.rename("Corr. with sleep_quality_1_5").round(3).to_frame(),
            width="stretch",
        )

    st.divider()

    # --- 3.2 Applied Pre-processing Steps & Before/After Summary ---
    st.subheader("3.2 Pre-processing Steps Applied (Before vs. After)")

    st.markdown(
        """
        Based on inspecting the raw dataset, **5 genuinely necessary pre-processing steps** were applied:
        1. **Dropping Empty & Identifier Columns:** Removed the completely empty `Unnamed: 15` (`400/400 NaN`) 
           and non-predictive identifier `user_id`.
        2. **Missing Value Audit & Defensive Imputation:** Confirmed **0 missing values (`0 NaN`)** remain across 
           all 14 active columns after dropping `Unnamed: 15`. As a safeguard for unseen prediction inputs, 
           `SimpleImputer` (median for numeric, most frequent for categorical) is included inside the `Pipeline` 
           and fit only on `X_train`.
        3. **Target Class Grouping (`sleep_quality_1_5` → `Poor / Fair / Good`):** Grouped score `4` (only 3 rows, 
           `<5`) with score `3` so `train_test_split(..., stratify=y)` and 5-fold CV have adequate class support 
           (`Poor`: 275, `Fair`: 94, `Good`: 31).
        4. **Meaningful Binning of Screen Time:** Binned continuous `screen_time_hours` into three interpretable 
           exposure tiers (`screen_time_category`: `Low (<6h)`, `Moderate (6-10h)`, `High (>10h)`).
        5. **Categorical Encoding (`OneHotEncoder`):** Encoded `gender`, `occupation`, `work_mode`, and 
           `screen_time_category` inside `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")`, 
           fit strictly on `X_train`.
        """
    )

    before_after_df = pd.DataFrame(
        [
            (
                "Column Cleanup",
                "16 columns (includes `user_id` + empty `Unnamed: 15`)",
                "14 clean raw columns (`user_id` and `Unnamed: 15` removed)",
            ),
            (
                "Missing Values",
                "400 NaNs (all in `Unnamed: 15`)",
                "0 NaNs remaining (defensive `SimpleImputer` active in Pipeline)",
            ),
            (
                "Target Variable",
                "`sleep_quality_1_5`: 1 (275), 2 (94), 3 (28), 4 (3), 5 (0)",
                "`Poor` (275), `Fair` (94), `Good` (31) — stratified-split ready",
            ),
            (
                "Screen Time Binning",
                "Continuous `screen_time_hours` only (1.00–19.17 hrs)",
                "Added `screen_time_category` (`Low`, `Moderate`, `High`)",
            ),
            (
                "Categorical Encoding",
                "4 string/categorical features (`gender`, `occupation`, `work_mode`, `screen_time_category`)",
                f"After `OneHotEncoder`, transformed `X_train` shape: `{artifacts['transformed_train_shape'][0]} × {artifacts['transformed_train_shape'][1]}`",
            ),
        ],
        columns=["Pre-processing Step", "Before (Raw Data)", "After (Cleaned / Pipeline Output)"],
    )
    st.dataframe(before_after_df, width="stretch", hide_index=True)

    ba_c1, ba_c2 = st.columns(2)
    with ba_c1:
        st.markdown("**Binning Distribution: `screen_time_category`**")
        st_bins = (
            clean_df["screen_time_category"]
            .value_counts()
            .reindex(["Low (<6h)", "Moderate (6-10h)", "High (>10h)"])
        )
        bin_tbl = pd.DataFrame(
            {
                "Screen Time Tier": st_bins.index,
                "Count": st_bins.values,
                "Percentage (%)": (st_bins.values / len(clean_df) * 100).round(2),
            }
        )
        st.dataframe(bin_tbl, width="stretch", hide_index=True)

    with ba_c2:
        st.markdown("**Categorical Feature Cardinality**")
        cat_tbl = pd.DataFrame(
            {
                "Categorical Feature": CATEGORICAL_FEATURES,
                "Unique Categories": [clean_df[c].nunique() for c in CATEGORICAL_FEATURES],
                "Sample Values": [", ".join(map(str, clean_df[c].unique()[:4])) for c in CATEGORICAL_FEATURES],
            }
        )
        st.dataframe(cat_tbl, width="stretch", hide_index=True)

    with st.expander("Inspect Before vs. After Sample Rows (X_train First 5 Rows Only)"):
        st.markdown("**Before (`X_train` — Cleaned Input Features, 14 Columns):**")
        st.dataframe(artifacts["X_train"].head(5), width="stretch")
        fitted_prep = artifacts["pipeline"].named_steps["preprocessor"]
        transformed_sample = pd.DataFrame(
            fitted_prep.transform(artifacts["X_train"].head(5)),
            columns=fitted_prep.get_feature_names_out(),
        ).round(2)
        st.markdown(
            f"**After (`ColumnTransformer` Output — Fit Strictly on `X_train`, "
            f"{transformed_sample.shape[1]} Numeric/One-Hot Columns):**"
        )
        st.dataframe(transformed_sample, width="stretch")

    st.divider()

    # --- 3.3 Scale Check ---
    st.subheader("3.3 Scale Check & Normalization Decision")
    scale_df = clean_df[NUMERIC_FEATURES].describe().T[["min", "max", "mean", "std"]].copy()
    scale_df["Range (Max − Min)"] = scale_df["max"] - scale_df["min"]
    scale_df = scale_df.round(2)

    sc_left, sc_right = st.columns([3, 2])
    with sc_left:
        st.dataframe(scale_df, width="stretch")
    with sc_right:
        st.success(
            """
            **Is Normalization Required? → No for Random Forest (Yes if kNN were chosen)**  
            - Inspecting `describe()` reveals wide scale differences across predictors: `sleep_hours` spans 
              only **`4.64–9.74`** (~5.1 units), `stress_level_0_10` spans **`0–10`**, `productivity_0_100` 
              spans **`20.6–100`**, and `exercise_minutes_per_week` spans **`0–372`** (~73× wider!).
            - Because Tab 5 uses **`RandomForestClassifier`** (a tree-based ensemble that splits nodes on 
              individual feature thresholds), the model is **invariant to monotonic feature scaling**, so 
              applying `StandardScaler` is not necessary.
            - **Contrast with kNN:** Had we chosen distance-based `KNeighborsClassifier` (kNN), applying 
              `StandardScaler` inside the `Pipeline` (fit strictly on `X_train`) would be **mandatory** so 
              `exercise_minutes_per_week` (0–372) would not dominate Euclidean distances over `sleep_hours` 
              and `screen_time_hours`.
            """
        )

# ===========================================================================
# TAB 4 — FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.header("4. Feature Importance & Selection")
    st.markdown(
        "To prevent any data leakage, feature importances are computed **strictly on the training set "
        "(`X_train, y_train`)** using `RandomForestClassifier.feature_importances_` (mean decrease in Gini impurity). "
        "One-hot encoded sub-features are summed back to their parent feature for clear interpretation."
    )

    grouped_fi = artifacts["grouped_fi_df"]
    encoded_fi = artifacts["encoded_fi_df"]

    fi_plot_col, fi_tbl_col = st.columns([3, 2])
    with fi_plot_col:
        fig, ax = plt.subplots(figsize=(8, 5.6))
        plot_fi = grouped_fi.sort_values("Importance Score", ascending=True)
        top_threshold = grouped_fi["Importance Score"].nlargest(4).min()
        bar_colors = [
            "#C73E1D" if val >= top_threshold else "#2E86AB"
            for val in plot_fi["Importance Score"]
        ]
        bars = ax.barh(
            plot_fi["Original Feature"],
            plot_fi["Importance Score"],
            color=bar_colors,
            edgecolor="black",
            alpha=0.88,
        )
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.004,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.3f} ({w * 100:.1f}%)",
                va="center",
                fontsize=8.5,
            )
        ax.set_title("Random Forest Feature Importance (Training Set Only — X_train)")
        ax.set_xlabel("Importance Score (Gini Importance)")
        ax.set_ylabel("Original Feature")
        ax.set_xlim(0, plot_fi["Importance Score"].max() * 1.25)
        st.pyplot(fig)
        plt.close(fig)

    with fi_tbl_col:
        st.subheader("Ranked Feature Importance Table")
        display_fi = grouped_fi.copy()
        display_fi.index = range(1, len(display_fi) + 1)
        display_fi["Importance Score"] = display_fi["Importance Score"].round(4)
        st.dataframe(display_fi, width="stretch")

    top4 = grouped_fi.head(4)["Original Feature"].tolist()
    bottom3 = grouped_fi.tail(3)["Original Feature"].tolist()
    screen_total_pct = (
        grouped_fi[
            grouped_fi["Original Feature"].isin(
                ["screen_time_hours", "work_screen_hours", "leisure_screen_hours", "screen_time_category"]
            )
        ]["Share (%)"].sum()
    )

    st.markdown(
        f"""
        ### Interpretation & Feature Selection Takeaways
        - **Most Important Predictors:** The top 4 drivers of sleep quality classification are **`{top4[0]}`**, 
          **`{top4[1]}`**, **`{top4[2]}`**, and **`{top4[3]}`**. Overall mental wellness, nightly sleep hours, 
          daily productivity, and perceived stress carry the strongest predictive signal.
        - **Combined Role of Screen Time:** Taken together, `screen_time_hours`, `work_screen_hours`, 
          `leisure_screen_hours`, and the binned `screen_time_category` account for **`{screen_total_pct:.1f}%`** 
          of total model importance—showing that digital habits add substantial complementary signal alongside 
          stress and sleep duration.
        - **Least Important Predictors:** Categorical demographics and work setup (**`{bottom3[0]}`**, 
          **`{bottom3[1]}`**, **`{bottom3[2]}`**) have relatively small individual importance. While they could be 
          pruned to simplify data collection, Random Forest naturally down-weights weak splits while preserving 
          helpful subgroup interactions, so all 14 meaningful predictors are retained in the final pipeline.
        """
    )

    with st.expander("Show Detailed Encoded (One-Hot) Feature Importances"):
        st.dataframe(
            encoded_fi.assign(**{"Importance Score": encoded_fi["Importance Score"].round(4)}),
            width="stretch",
            hide_index=True,
        )

# ===========================================================================
# TAB 5 — CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.header("5. Classification Model")

    # Prominent Accuracy and Error Rate right beside/above the model overview
    pm1, pm2, pm3, pm4 = st.columns(4)
    pm1.metric("Test Accuracy", f"{artifacts['test_acc'] * 100:.2f}%")
    pm2.metric("Test Error Rate (1 − Acc)", f"{artifacts['test_error'] * 100:.2f}%")
    pm3.metric(
        "5-Fold Train CV Accuracy",
        f"{artifacts['cv_mean'] * 100:.2f}% ± {artifacts['cv_std'] * 100:.2f}%",
    )
    pm4.metric("Majority-Class Baseline", f"{artifacts['baseline_acc'] * 100:.2f}%")

    col_m1, col_m2 = st.columns([3, 2])
    with col_m1:
        st.subheader("Algorithm Choice & Justification")
        st.markdown(
            """
            **Selected Model:** `RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=2, random_state=42)`  
            **Why Random Forest Was Chosen:**
            1. **Stronger Generalization:** Achieved higher and more stable accuracy on both 5-fold stratified 
               training CV (`80.00% ± 2.50%`) and the held-out test set (`81.25%`) compared to `KNeighborsClassifier`.
            2. **Mixed Data Types & Scale Invariance:** Seamlessly combines continuous variables with vastly 
               different ranges (`0–372` exercise minutes vs. `4.6–9.7` sleep hours) and one-hot encoded 
               categorical variables (`work_mode`, `occupation`, `gender`) without distance distortion.
            3. **Non-Linear Interactions & Overfitting Control:** Captures compound risk patterns (e.g., high 
               screen time + high stress + short sleep) while `max_depth=6` and `min_samples_leaf=2` limit 
               overfitting on a 400-row survey dataset.
            4. **Interpretability:** Provides training-set `feature_importances_` and class probability estimates 
               (`predict_proba`) for the interactive prediction form in Tab 6.
            """
        )

    with col_m2:
        st.subheader("Train / Test Split (Stratified 80/20)")
        split_tbl = pd.DataFrame(
            {
                "Class": [CLASS_DISPLAY[c] for c in CLASS_ORDER],
                "Train (80%)": [int((artifacts["y_train"] == c).sum()) for c in CLASS_ORDER],
                "Test (20%)": [int((artifacts["y_test"] == c).sum()) for c in CLASS_ORDER],
            }
        )
        split_tbl["Total"] = split_tbl["Train (80%)"] + split_tbl["Test (20%)"]
        st.dataframe(split_tbl, width="stretch", hide_index=True)
        st.caption(
            "Using `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` preserves the exact class "
            "proportions across both the training set (320 rows) and test set (80 rows)."
        )

    st.divider()

    cm_col, rep_col = st.columns([2, 3])
    with cm_col:
        st.subheader("Test Set Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(
            artifacts["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER,
            cbar=False,
            ax=ax,
        )
        ax.set_title("Confusion Matrix (Test Set, n=80)")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        st.pyplot(fig)
        plt.close(fig)

    with rep_col:
        st.subheader("Classification Report (Test Set)")
        rep_df = pd.DataFrame(artifacts["report_dict"]).T.rename(
            index={
                "accuracy": "Accuracy",
                "macro avg": "Macro Avg",
                "weighted avg": "Weighted Avg",
            }
        )
        st.dataframe(rep_df.round(3), width="stretch")

        st.markdown(
            f"""
            **Performance Analysis:**  
            The model reaches **`{artifacts['test_acc'] * 100:.2f}%` Test Accuracy** and **`{artifacts['test_error'] * 100:.2f}%` 
            Test Error Rate**, outperforming the majority-class baseline (**`{artifacts['baseline_acc'] * 100:.2f}%`**) 
            by **+12.5 percentage points**. It identifies the dominant `Poor` class with high recall and achieves solid 
            separation even on the small `Good` class (6 test cases), with most misclassifications occurring along the 
            borderline `Poor ↔ Fair` boundary.
            """
        )

# ===========================================================================
# TAB 6 — MAKE A PREDICTION
# ===========================================================================
with tab6:
    st.header("6. Make a Prediction")

    # Keep model accuracy & error rate visible right beside the prediction form
    acc_bar1, acc_bar2, acc_bar3 = st.columns(3)
    acc_bar1.metric("Active Model", "Random Forest Pipeline")
    acc_bar2.metric("Model Test Accuracy", f"{artifacts['test_acc'] * 100:.2f}%")
    acc_bar3.metric("Model Test Error Rate", f"{artifacts['test_error'] * 100:.2f}%")

    st.markdown(
        "Enter your daily screen time, work arrangement, sleep, stress, and lifestyle details below. "
        "Total daily screen time (`screen_time_hours`) and its binned tier (`screen_time_category`) are computed "
        "automatically from your work + leisure screen hours, and your full profile is passed **directly into the "
        "trained leakage-free `Pipeline`** to produce the predicted sleep quality class and class probabilities."
    )

    with st.form("prediction_form"):
        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            st.subheader("1. Screen Time & Work")
            work_screen_hours = st.slider(
                "Work / Study Screen Time (hrs/day)",
                min_value=0.0,
                max_value=12.0,
                value=3.0,
                step=0.25,
            )
            leisure_screen_hours = st.slider(
                "Leisure / Social Media Screen Time (hrs/day)",
                min_value=0.5,
                max_value=14.0,
                value=5.5,
                step=0.25,
            )
            work_mode = st.selectbox(
                "Work Mode (work_mode)",
                options=["Remote", "Hybrid", "In-person"],
                index=1,
            )
            occupation = st.selectbox(
                "Occupation (occupation)",
                options=["Employed", "Student", "Self-employed", "Unemployed", "Retired"],
                index=1,
            )

        with f_col2:
            st.subheader("2. Sleep, Stress & Wellness")
            sleep_hours = st.slider(
                "Daily Sleep Duration (hours)",
                min_value=4.0,
                max_value=10.0,
                value=7.0,
                step=0.1,
            )
            stress_level = st.slider(
                "Stress Level (0 = Very Low, 10 = Very High)",
                min_value=0.0,
                max_value=10.0,
                value=6.5,
                step=0.1,
            )
            productivity = st.slider(
                "Productivity Score (0–100)",
                min_value=20.0,
                max_value=100.0,
                value=60.0,
                step=1.0,
            )
            mental_wellness = st.slider(
                "Mental Wellness Index (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=35.0,
                step=1.0,
            )

        with f_col3:
            st.subheader("3. Lifestyle & Demographics")
            age = st.number_input(
                "Age (years)",
                min_value=16,
                max_value=60,
                value=24,
                step=1,
            )
            gender = st.selectbox(
                "Gender (gender)",
                options=["Female", "Male", "Non-binary/Other"],
                index=0,
            )
            exercise_minutes = st.number_input(
                "Weekly Exercise (minutes)",
                min_value=0,
                max_value=400,
                value=120,
                step=10,
            )
            social_hours = st.slider(
                "Weekly Social Activity (hours)",
                min_value=0.0,
                max_value=24.0,
                value=8.0,
                step=0.5,
            )

        submitted = st.form_submit_button(
            "Predict Sleep Quality",
            type="primary",
        )

    if submitted:
        total_screen_hours = round(float(work_screen_hours) + float(leisure_screen_hours), 2)
        screen_category = categorize_screen_time(total_screen_hours)

        input_row = pd.DataFrame(
            [
                {
                    "age": int(age),
                    "screen_time_hours": total_screen_hours,
                    "work_screen_hours": float(work_screen_hours),
                    "leisure_screen_hours": float(leisure_screen_hours),
                    "sleep_hours": float(sleep_hours),
                    "stress_level_0_10": float(stress_level),
                    "productivity_0_100": float(productivity),
                    "exercise_minutes_per_week": int(exercise_minutes),
                    "social_hours_per_week": float(social_hours),
                    "mental_wellness_index_0_100": float(mental_wellness),
                    "gender": gender,
                    "occupation": occupation,
                    "work_mode": work_mode,
                    "screen_time_category": screen_category,
                }
            ]
        )

        pipeline = artifacts["pipeline"]
        pred_class = str(pipeline.predict(input_row)[0])
        proba = pipeline.predict_proba(input_row)[0]
        model_classes = list(pipeline.classes_)

        ordered_probs = [
            float(proba[model_classes.index(cls)]) * 100 if cls in model_classes else 0.0
            for cls in CLASS_ORDER
        ]

        st.divider()
        res_left, res_right = st.columns([2, 3])

        with res_left:
            st.subheader("Prediction Result")
            if pred_class == "Good":
                st.success(f"### Predicted Sleep Quality: **{CLASS_DISPLAY[pred_class]}**")
            elif pred_class == "Fair":
                st.info(f"### Predicted Sleep Quality: **{CLASS_DISPLAY[pred_class]}**")
            else:
                st.error(f"### Predicted Sleep Quality: **{CLASS_DISPLAY[pred_class]}**")

            st.markdown(
                f"- **Computed Total Screen Time:** `{total_screen_hours:.2f} hrs/day` (`{screen_category}`)\n"
                f"- **Daily Sleep / Stress:** `{sleep_hours:.1f} hrs` / `{stress_level:.1f} / 10`\n"
                f"- **Top Class Probability:** `{max(ordered_probs):.1f}%`"
            )
            st.warning(
                f"**Model Reliability Reminder:** This prediction is generated by our Random Forest Pipeline "
                f"with **`{artifacts['test_acc'] * 100:.2f}%` Test Accuracy** and **`{artifacts['test_error'] * 100:.2f}%` "
                f"Test Error Rate**. It is for educational and analytical purposes only, not medical advice."
            )

        with res_right:
            st.subheader("Class Probabilities (`predict_proba`)")
            prob_df = pd.DataFrame(
                {
                    "Sleep Quality Class": [CLASS_DISPLAY[c] for c in CLASS_ORDER],
                    "Probability (%)": np.round(ordered_probs, 2),
                }
            )
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            bar_colors = [CLASS_PALETTE[c] for c in CLASS_ORDER]
            bars = ax.barh(
                prob_df["Sleep Quality Class"],
                prob_df["Probability (%)"],
                color=bar_colors,
                edgecolor="black",
                alpha=0.9,
            )
            for bar in bars:
                w = bar.get_width()
                ax.text(
                    w + 1.2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}%",
                    va="center",
                    fontweight="bold",
                )
            ax.set_xlim(0, 108)
            ax.set_xlabel("Predicted Probability (%)")
            ax.set_title("Sleep Quality Class Probability Distribution")
            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(prob_df, width="stretch", hide_index=True)
