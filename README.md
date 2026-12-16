# Student Final Grade Prediction

A Streamlit app for exploring and predicting Mathematics final grades (G3) using the UCI Student Performance dataset.

## Project workflow

1. **Load the raw data** from `data/student-mat.csv` (semicolon-delimited; 395 Mathematics student records).
2. **Explore and check it** in the app: data types, missing-value counts, distinct-value counts, raw rows, descriptive statistics, grade distribution, G2/G3 relationship, and numeric correlations.
3. **Prepare inputs** inside scikit-learn pipelines: one-hot encode categorical variables; for Polynomial Regression, standardize numeric variables and add degree-two terms. UCI reports no missing values.
4. **Compare regression models**: Multiple Linear Regression, Polynomial Regression (degree 2), and Random Forest Regression.
5. **Evaluate** with five-fold cross-validation using MAE, MSE, RMSE, and R².

The app compares each model with and without G1/G2. UCI notes that these earlier grades strongly correlate with G3. The without-prior-grades version is a more realistic early prediction scenario. Correlations and model results describe association and prediction, not causation.

## Dataset

Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

The included Mathematics CSV is the raw UCI dataset, shared under CC BY 4.0. It is stored in `data/student-mat.csv`. The app does not need to download data at runtime.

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
