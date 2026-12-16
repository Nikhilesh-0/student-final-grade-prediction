import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓", layout="wide")

DATA_PATH = "data/student-mat.csv"
TARGET = "G3"
PRIOR_GRADES = ["G1", "G2"]
PREDICTION_FEATURES = ["failures", "absences", "schoolsup", "goout", "Medu", "studytime"]


@st.cache_data(show_spinner="Loading the UCI Mathematics dataset...")
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")


def make_pipeline(model_name, numeric, categorical):
    if model_name == "Polynomial Regression":
        numeric_steps = Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ])
    else:
        numeric_steps = "passthrough"

    prep = ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    if model_name == "Multiple Linear Regression":
        regressor = LinearRegression()
    elif model_name == "Polynomial Regression":
        regressor = LinearRegression()
    else:
        regressor = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                          random_state=42, n_jobs=-1)
    return Pipeline([("prep", prep), ("model", regressor)])


@st.cache_data(show_spinner="Comparing models with cross-validation...")
def compare_models(frame, include_prior_grades):
    predictors = [c for c in frame.columns if c != TARGET]
    if not include_prior_grades:
        predictors = [c for c in predictors if c not in PRIOR_GRADES]
    numeric = frame[predictors].select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in predictors if c not in numeric]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name in ["Multiple Linear Regression", "Polynomial Regression", "Random Forest Regression"]:
        model = make_pipeline(name, numeric, categorical)
        scores = cross_validate(
            model, frame[predictors], frame[TARGET], cv=cv,
            scoring={"mae": "neg_mean_absolute_error",
                     "mse": "neg_mean_squared_error", "r2": "r2"},
        )
        rows.append({
            "Model": name,
            "MAE": -scores["test_mae"].mean(),
            "MSE": -scores["test_mse"].mean(),
            "RMSE": np.sqrt(-scores["test_mse"]).mean(),
            "R²": scores["test_r2"].mean(),
        })
    return pd.DataFrame(rows).sort_values("RMSE"), predictors, numeric, categorical


st.title("🎓 Student Final Grade Predictor")
st.caption("Predicting Mathematics final grades (G3) with the UCI Student Performance dataset.")
st.info("This is a classroom project using a small historical dataset. Predictions are estimates, not judgments about a student's ability.")

try:
    data = load_data()
except Exception as exc:
    st.error(f"Could not load the local dataset file. Confirm data/student-mat.csv is present in the repository. Details: {exc}")
    st.stop()

st.subheader("Explore the data")
st.write("Start with the raw dataset, check data quality, and inspect grade relationships before comparing models.")
with st.expander("Dataset structure and data quality", expanded=True):
    st.write(f"**{data.shape[0]} rows · {data.shape[1]} columns · Mathematics subject**")
    quality = pd.DataFrame({
        "Data type": data.dtypes.astype(str),
        "Missing values": data.isna().sum(),
        "Distinct values": data.nunique(),
    })
    st.dataframe(quality, use_container_width=True)
    st.caption("UCI reports no missing values. We check it here as part of the workflow instead of silently imputing values.")
    st.write("**Raw data preview**")
    st.dataframe(data.head(10), use_container_width=True, hide_index=True)

with st.expander("Univariate and relationship checks"):
    numeric_summary = data.describe().T
    st.write("**Numeric summary**")
    st.dataframe(numeric_summary, use_container_width=True)
    eda_left, eda_right = st.columns(2)
    with eda_left:
        st.write("**Final grade (G3) distribution**")
        st.bar_chart(data[TARGET].value_counts().sort_index())
    with eda_right:
        st.write("**Prior grades vs final grade**")
        st.scatter_chart(data, x="G2", y=TARGET, color="school")
    corr = data.select_dtypes(include=np.number).corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    st.write("**Numeric variables most correlated with G3 (descriptive, not causal)**")
    st.dataframe(corr.rename("Correlation with G3").to_frame().head(10).style.format("{:.3f}"), use_container_width=True)

with st.sidebar:
    st.header("Model setup")
    use_prior = st.toggle("Include previous grades (G1 and G2)", value=True)
    st.caption("Compare this with the version that excludes G1/G2 to see how much earlier grades contribute.")

comparison, features, numeric_cols, categorical_cols = compare_models(data, use_prior)
st.subheader("Model comparison")
st.caption(f"Five-fold cross-validation · {'G1/G2 included' if use_prior else 'G1/G2 excluded'}")
st.dataframe(comparison.style.format({"MAE": "{:.2f}", "MSE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}"}), use_container_width=True, hide_index=True)
best_name = comparison.iloc[0]["Model"]
st.success(f"Lowest average RMSE: **{best_name}**")

left, right = st.columns([1, 1])
with left:
    st.subheader("Predict an individual grade")
    st.write("This shorter form uses a Random Forest trained on six inputs, without G1/G2.")
    st.caption("Inputs were selected from no-prior-grades Random Forest permutation importance, with sex and family occupation omitted.")
    prediction_numeric = data[PREDICTION_FEATURES].select_dtypes(include=np.number).columns.tolist()
    prediction_categorical = [c for c in PREDICTION_FEATURES if c not in prediction_numeric]
    with st.form("prediction_form"):
        values = {}
        for col in PREDICTION_FEATURES:
            label = col.replace("_", " ").title()
            if col in prediction_categorical:
                choices = sorted(data[col].dropna().unique().tolist())
                values[col] = st.selectbox(label, choices)
            else:
                low, high = int(data[col].min()), int(data[col].max())
                default = int(data[col].median())
                values[col] = st.number_input(label, min_value=low, max_value=high, value=default, step=1)
        submitted = st.form_submit_button("Predict final grade", type="primary")
    if submitted:
        model = make_pipeline("Random Forest Regression", prediction_numeric, prediction_categorical)
        model.fit(data[PREDICTION_FEATURES], data[TARGET])
        prediction = float(model.predict(pd.DataFrame([values]))[0])
        prediction = float(np.clip(prediction, 0, 20))
        st.metric("Estimated final grade (G3)", f"{prediction:.1f} / 20")
        st.caption("This compact model's five-fold cross-validation RMSE is about 4.03 grade points (R² ≈ 0.21). Treat an individual estimate cautiously.")

with right:
    st.subheader("Dataset snapshot")
    a, b, c = st.columns(3)
    a.metric("Students", len(data))
    b.metric("Input variables", len(data.columns) - 1)
    c.metric("Average G3", f"{data[TARGET].mean():.1f} / 20")
    st.write("**Final grade distribution**")
    st.bar_chart(data[TARGET].value_counts().sort_index())
    st.write("**Largest no-prior-grade signals**")
    importance = pd.read_csv("analysis/no_prior_feature_importance.csv").set_index("feature")
    st.bar_chart(importance["mean_mae_increase"].head(6))
    st.caption("Permutation importance is model-specific and describes reliance, not causation. The Mathematics CSV has 33 fields; the individual form uses six.")

with st.expander("How to read the results"):
    st.markdown("""
    - **MAE** is the average absolute prediction error, in grade points. Lower is better.
    - **MSE** squares errors, so larger mistakes count more. Lower is better.
    - **RMSE** is in grade points and penalizes larger errors more than MAE. Lower is better.
    - **R²** describes the share of grade variation explained by the model. Closer to 1 is better.
    - **With G1/G2** predicts using the first and second period grades. **Without G1/G2** evaluates demographic, family, school, social, study, and attendance information without earlier grades.
    
    Cross-validation averages results across five held-out folds. These are associations in this dataset; they do not show that a factor causes a grade change.
    """)
st.divider()
st.caption("Data: UCI Machine Learning Repository, Student Performance. Models: Multiple Linear Regression, Polynomial Regression (degree 2), and Random Forest Regression.")
