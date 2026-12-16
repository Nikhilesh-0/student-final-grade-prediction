# Student Final Grade Prediction — Project Report

## 1. Problem statement

This project predicts a student's Mathematics final-period grade (`G3`, on a 0–20 scale) from demographic, family, school, social, study, attendance, and previous-grade variables. The project compares regression algorithms, evaluates model performance, and examines which inputs the fitted model relies on most.

## 2. Dataset

The project uses the Mathematics file from Cortez's UCI Student Performance dataset. The raw file is kept unchanged at `data/student-mat.csv`; it has 395 records, 33 columns, and uses semicolon delimiters. The 32 predictors comprise 30 non-grade variables plus `G1` and `G2`; `G3` is the target. UCI reports no missing values and specifically notes the strong relationship between G1/G2 and G3.

Source: Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. The dataset is distributed under CC BY 4.0; attribution is provided here and in the app.

## 3. EDA and data preparation

The reproducible exploration is in [`notebooks/01_student_performance_eda.ipynb`](notebooks/01_student_performance_eda.ipynb). It checks data shape, types, missing values, duplicates, grade range, distributions, numeric relationships, and selected categorical group summaries. It also plots the grade distribution, attendance, G1/G2 against G3, and study-time groups.

No missing values were found in the source, so no imputation was needed. The raw CSV is not overwritten. Categorical inputs are one-hot encoded inside each model pipeline. Polynomial Regression standardizes numeric predictors and generates degree-two terms. These preprocessing steps are fitted within each training fold.

## 4. Modeling approach

The target is G3. The compared models are the syllabus-aligned Multiple Linear Regression, Polynomial Regression (degree 2), and Random Forest Regression. Models are evaluated using five-fold shuffled cross-validation (`random_state=42`). Metrics are MAE, MSE, RMSE, and R². Lower MAE/MSE/RMSE is better; higher R² is better.

Two prediction scenarios are compared:

- **With G1/G2:** predicts G3 after the first two assessment grades are known.
- **Without G1/G2:** predicts G3 using the other student information, a more challenging early-prediction scenario.

## 5. Model comparison

Cross-validated averages from the current analysis run:

| Scenario | Model | MAE | MSE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| With G1/G2 | Multiple Linear Regression | 1.38 | 4.26 | 2.06 | 0.792 |
| With G1/G2 | Polynomial Regression | 2.22 | 10.75 | 3.20 | 0.448 |
| With G1/G2 | Random Forest Regression | **1.02** | **2.68** | **1.60** | **0.869** |
| Without G1/G2 | Multiple Linear Regression | 3.42 | 19.86 | 4.45 | 0.026 |
| Without G1/G2 | Polynomial Regression | 4.39 | 33.86 | 5.76 | -0.716 |
| Without G1/G2 | Random Forest Regression | **2.87** | **14.37** | **3.78** | **0.306** |

The Random Forest performed best in both scenarios. Including G1/G2 substantially improves prediction because those grades are direct earlier measures of achievement in the same subject. The no-prior-grade results are much weaker; this is important context when presenting the app's predictions. Polynomial Regression did not improve performance in this run.

## 6. Feature contribution and compact prediction form

For the no-prior-grade Random Forest, permutation importance was computed by shuffling each original feature within each held-out fold and measuring the change in MAE. The largest mean MAE increases were:

| Feature | Mean MAE increase |
|---|---:|
| Past class failures | 0.454 |
| Absences | 0.435 |
| School support | 0.069 |
| Going out with friends | 0.047 |
| Mother's education | 0.043 |
| Mother's job | 0.042 |
| Sex | 0.041 |
| Guardian | 0.033 |
| Study time | 0.032 |

The single-prediction form uses six understandable, practical inputs: past failures, absences, school support, going out, mother's education, and study time. Sex and family occupation were left out of the form. The compact six-input Random Forest achieved MAE 3.06, RMSE 4.03, and R² 0.214 in the same cross-validation setup, compared with MAE 2.87, RMSE 3.78, and R² 0.306 for the full no-prior model. The form is shorter, with a modest performance cost.

Importance is model- and sample-dependent. It measures reliance in this analysis, not causal influence. Correlated predictors can share or distort importance.

## 7. Conclusion

Random Forest Regression is the strongest of the three syllabus models for this dataset. Earlier period grades provide the most useful predictive information. Without them, student background and behavior variables explain less of the observed grade variation, so predictions have substantially larger errors. A compact input form is more usable, but the model's typical error is still about four grade points.

## 8. Limitations

- The data covers 395 Mathematics students from two Portuguese schools and may not represent other institutions or student populations.
- Cross-validation results estimate performance on similar records; they are not a guarantee for a new school or future cohort.
- The compact model has limited explanatory power.
- Results are associations and predictions, not evidence that changing any listed feature would change a student's grade.
- The dataset is historical and small; group-wise findings may be unstable.

## 9. Reproducibility

Run the EDA/model notebook from the repository root using the dependencies in `requirements-analysis.txt`. It reads the raw CSV and regenerates the quality checks, plots, model table, and held-out-fold feature-importance analysis. The Streamlit app provides the interactive prediction and comparison view.
