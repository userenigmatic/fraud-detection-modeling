# Fraud Detection Modeling Project

## Overview
This project explores fraud detection on synthetic financial transaction data (500k rows, 44 features).  
It consists of two main parts:
- **EDA** (fraud_analysis_eda.ipynb): transaction trends, customer behaviour, merchant risk, and geography.  
- **Modeling** (fraud_modeling.ipynb): clustering exploration, supervised fraud prediction, feature importance, deployment pipeline.

## Models Compared
- Logistic Regression: Recall 74%, Precision 4%  
- Random Forest: Recall 45%, Precision 87%  
- LightGBM: Recall 92%, Precision 22%, ROC AUC 0.99  

## Key Features
- Transaction amount (log scale)
- Time features (hour, day of week, weekend flag)
- Customer activity counts (1, 7, 30 days)
- Merchant risk scores (1, 7, 30, 90 days)
- Transaction category and state

## Results
LightGBM was selected for deployment due to its high recall and best overall AUC.  
The pipeline is saved with joblib and can be used to score new transactions.  

## Repo Structure
```
fraud_modeling_project/
  README.md
  requirements.txt
  .gitignore
  LICENSE
  data/
  notebooks/
  src/
  tests/
  docs/
```

## How to Run
1. Create a virtual environment (Python 3.11+).  
2. Install dependencies:  
   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebooks in Jupyter or VSCode.  
4. Example to load the trained pipeline:  
   ```python
   import joblib
   model = joblib.load("fraud_detection_model.pkl")
   ```

## Disclaimer
This project is for educational purposes only and uses synthetic data.  
It is not a production-ready fraud detection system.

## Visuals

### EDA Highlights
- Fraud over time
- Fraud by merchant category
- Fraud distribution by state

<p align="center">
  <img src="docs/screenshots/fraud_trends_eda/fraud_over_time.png" width="350">
  <img src="docs/screenshots/fraud_trends_eda/fraud_by_state.png" width="350">
</p>

### Modeling Results
- Confusion Matrix (LightGBM)
- ROC Curve (LightGBM)
- Feature Importance (LightGBM)

<p align="center">
  <img src="docs/screenshots/fraud_modeling_charts/cm_lightgbm.png" width="350">
  <img src="docs/screenshots/fraud_modeling_charts/roc_lightgbm.png" width="350">
  <img src="docs/screenshots/fraud_modeling_charts/feature_importance.png" width="350">
</p>

## Data
The full dataset (500k transactions) is too large for GitHub (≈185MB).  
A 5k sample is provided in `/data/fraud_data_sample.csv` to allow quick testing.  
The full dataset is synthetic and can be generated or requested separately.
