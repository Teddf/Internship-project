# Threshold_breach_alert
Early-warning model for mobile-game user-acquisition financing, built during my
Data Science internship at a fintech company (Dec 2025 – Mar 2026).
Published with the company's permission; company, project and table names have been removed.

## Problem
Each financed game cohort has a monthly ROAS threshold. The goal is to flag,
as early in the month as possible, which cohorts will miss it, to both provide 
feedback to the team and the financed game. 

## Approach
- **Snapshot models:** a separate XGBoost classifier for each snapshot day
  (7, 14, 21, 28), each using only data available up to that day.
- **Features (15):** month-to-date revenue and spend, 7- and 14-day rolling
  windows and volatility, gap to the ROAS target, spend acceleration, and
  smoothed historic breach rates per game.
- **Training:** split by time (the last 6 months are held out), class-imbalance
  weighting, probability calibration, and a tuned decision threshold for each
  snapshot day.
- **Explanations:** SHAP explanations for each client alongside every alert.

## Results (held-out last 6 months · 63 cohorts, 25 breaches, 10 games)

| Snapshot day | ROC-AUC | PR-AUC | Brier |   ECE | Recall | Precision |
|-------------:|--------:|-------:|------:|------:|-------:|----------:|
|            7 |    0.92 |   0.84 | 0.115 | 0.147 |   1.00 |      0.81 |
|           14 |    0.90 |   0.79 | 0.117 | 0.111 |   0.80 |      0.83 |
|           21 |    0.91 |   0.82 | 0.104 | 0.106 |   0.92 |      0.85 |
|           28 |    0.94 |   0.89 | 0.060 | 0.060 |   1.00 |      0.89 |

Recall and precision use a separate decision threshold for each snapshot day, so they are not directly comparable across days. ROC-AUC, PR-AUC and Brier score do not depend on the threshold. ECE is calibration error over 10 bins. The test set is small, so treat differences of a few hundredths as noise.

## Structure
`data_loader.py` loads the data from BigQuery (table names are set through
environment variables, see `config.py`) · `features*.py` and
`feature_*.py` build the features · `train.py` / `model.py` train the models ·
`evaluation.py` produces the metrics · `explainability_shap_explainer.py`
builds the SHAP explanations · `serve.py` scores new cohorts and raises alerts ·
`analysis_*.py` contains the error analysis and plots.

Stack: Python, BigQuery, pandas, XGBoost, scikit-learn, SHAP.
