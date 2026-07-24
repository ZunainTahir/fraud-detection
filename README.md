# Credit Card Fraud Detection

## Overview
Detecting fraudulent credit card transactions in a severely imbalanced dataset (0.17% fraud rate), using this as a case study in why accuracy is a misleading metric for imbalanced classification, and how different techniques (class weighting, SMOTE, ensemble methods) trade off precision against recall.

## Key Findings
- **A trivial "always predict legit" model would score 99.83% accuracy while catching zero fraud** — motivating this entire project.
- Baseline Logistic Regression: high accuracy (99.9%) but only 70% fraud recall.
- Class weighting / SMOTE dramatically boosted recall (92%) but collapsed precision to 6% (1,300+ false alarms) — a real precision-recall tradeoff, not a bug.
- **Random Forest (class-weighted)**: strong balance — 91% precision, 79% recall, only 8 false alarms.
- **XGBoost (hyperparameter-tuned, final model)**: 89% precision, 84% recall, only 10 false alarms, ROC-AUC 0.978 — best result overall, tuned via GridSearchCV scoring on fraud-class F1 (not accuracy or default scoring).
- ROC-AUC alone would have hidden real differences between models — precision, recall, and confusion matrices were essential for an honest comparison.

## Feature Importance
The tuned XGBoost model relies overwhelmingly on a single feature, `V14`, which accounts for over 60% of total feature importance — more than 10x any other feature. `V4` and `V12` are secondary contributors. Since features V1-V28 are PCA-anonymized for privacy, their real-world meaning is unknown; the finding shows the model depends on one dominant latent pattern rather than a broad combination of signals. Notably, `Amount` — the only fully interpretable feature — ranks lowest among the top 10, suggesting transaction amount alone is a weak fraud indicator in this dataset.

## Methodology
1. Explored severe class imbalance (492 fraud / 284,807 transactions)
2. Stratified train/test split to preserve fraud ratio in both sets
3. Scaled `Time`/`Amount` features (V1-V28 already PCA-scaled)
4. Trained baseline Logistic Regression — demonstrated the accuracy trap
5. Applied class weighting and SMOTE — demonstrated the precision-recall tradeoff
6. Trained Random Forest and XGBoost with class weighting
7. Compared all models via precision, recall, F1, confusion matrix, and ROC-AUC
8. Hyperparameter-tuned XGBoost using GridSearchCV, scoring on fraud-class F1 (not accuracy) to properly optimize for the imbalanced problem

## Data Source
[Credit Card Fraud Detection (Kaggle, MLG-ULB)](https://www.kaggle.com/mlg-ulb/creditcardfraud)

## Project Structure
```
fraud-detection/
├── data/raw/              # Not tracked in git
├── notebooks/01_fraud_detection.ipynb
├── outputs/figures/
├── requirements.txt
```

## How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Download `creditcard.csv` into `data/raw/`, then run the notebook.

## Tools Used
Python, pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn (SMOTE), XGBoost