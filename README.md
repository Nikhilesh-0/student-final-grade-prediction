# Student Final Grade Prediction

A Streamlit app for exploring and predicting Mathematics final grades (G3) using the UCI Student Performance dataset.

## Project workflow

The written analysis and results are in [PROJECT_REPORT.md](PROJECT_REPORT.md); the reproducible notebook is in [notebooks/01_student_performance_eda.ipynb](notebooks/01_student_performance_eda.ipynb).

1. **Load the raw data** from `data/student-mat.csv` (semicolon-delimited; 395 Mathematics student records).
2. **Explore and check it** in the app: data types, missing-value counts, distinct-value counts, raw rows, descriptive statistics, grade distribution, G2/G3 relationship, and numeric correlations.
3. **Prepare inputs** inside scikit-learn pipelines: one-hot encode categorical variables; for Polynomial Regression, standardize numeric variables and add degree-two terms. UCI reports no missing values.
4. **Compare regression models**: Multiple Linear Regression, Polynomial Regression (degree 2), and Random Forest Regression.
5. **Evaluate** with five-fold cross-validation using MAE, MSE, RMSE, and R².

The app compares each model with and without G1/G2. UCI notes that these earlier grades strongly correlate with G3. The without-prior-grades version is a more realistic early prediction scenario. Correlations and model results describe association and prediction, not causation.

## Dataset

Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

The included Mathematics CSV is the raw UCI dataset, shared under CC BY 4.0. It is stored in `data/student-mat.csv`. The app does not need to download data at runtime.

## Findings from the first analysis pass

On five-fold cross-validation with a fixed shuffle seed, the full Random Forest without G1/G2 used 30 inputs and achieved MAE 2.87, RMSE 3.78, and R² 0.31. A compact six-input Random Forest achieved MAE 3.06, RMSE 4.03, and R² 0.21. The compact form is easier to use, with a modest reduction in predictive performance.

The compact form uses failures, absences, school support, going out, mother's education, and study time. We selected these from held-out-fold permutation-importance results and kept sex and family occupation out of the user form. The strongest model reliance signals were failures and absences. Importance describes model reliance in these folds; it does not establish cause, and rankings can change with another sample or model.

These are preliminary results from one cross-validation setup. The notebook reproduces the analysis and is the place to inspect, discuss, and revise these decisions.

## Run the analysis notebook

From the repository root:

```bash
pip install -r requirements-analysis.txt
jupyter notebook notebooks/01_student_performance_eda.ipynb
```

The notebook reads the raw file, checks data quality, explores relationships, compares the three regression methods in both grade scenarios, calculates held-out-fold permutation importance, and evaluates the compact app feature set. It does not alter the raw CSV.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\\Scripts\\activate`.

## Deploy on Streamlit Community Cloud

Choose this repository, branch `main`, and main file `app.py`. Streamlit installs dependencies from `requirements.txt`.
