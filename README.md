# Student Final Grade Prediction

A Streamlit app for predicting Mathematics final grades (G3) from the UCI Student Performance dataset.

## What the app does

- Compares three regression methods: Multiple Linear Regression, Polynomial Regression (degree 2), and Random Forest Regression.
- Compares each setup with and without the previous period grades (G1 and G2).
- Reports MAE, MSE, RMSE, and R² using five-fold cross-validation.
- Predicts an individual student's final grade using the selected model.
- Shows a small dataset snapshot and grade distribution.

The methods align with the course syllabus: regression, regression performance metrics, and Random Forests under ensemble learning.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\\Scripts\\activate`.

The app downloads `student-mat.csv` from the UCI Student Performance dataset when it starts, so an internet connection is required.

## Deploy on Streamlit Community Cloud

1. Sign in to Streamlit Community Cloud and connect your GitHub account.
2. Choose **Create app**, then select `Nikhilesh-0/student-final-grade-prediction`.
3. Set the branch to `main` and the main file path to `app.py`.
4. Deploy. Streamlit installs the packages from `requirements.txt`.

## Dataset

Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

This app uses only the Mathematics file, `student-mat.csv`. The dataset's grades range from 0 to 20. The model results describe patterns in this dataset and should not be interpreted as causal effects or as a definitive assessment of an individual student.
