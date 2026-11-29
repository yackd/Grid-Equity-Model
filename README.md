# Grid-Equity-Model: Predicting Power Grid Vulnerability in Greater Houston

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Explainability-SHAP](https://img.shields.io/badge/Explainability-SHAP-green.svg)](https://shap.readthedocs.io/)

An end-to-end Civic Data Science and Machine Learning pipeline investigating the intersection of socioeconomic disparities, urban housing age, and electrical distribution vulnerability across **246 ZIP codes in Greater Houston, Texas**.

---

## Abstract & Motivation
Severe weather events in the Gulf Coast region disproportionately disrupt residential power infrastructure. This repository implements a reproducible machine learning framework that integrates U.S. Census American Community Survey (ACS) 5-Year socioeconomic records with modeled electrical distribution parameters. Using Gradient Boosted Decision Trees (**XGBoost**) and game-theoretic **SHAP (SHapley Additive exPlanations)** attribution, the model identifies high-vulnerability outage zones and quantifies the primary physical and socioeconomic drivers of grid inequity.

---

## Model Performance & Key Findings
Evaluated on a stratified 80/20 out-of-sample test split ($n_{\text{train}} = 196$, $n_{\text{test}} = 50$):

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **Test Accuracy** | **88.0%** | Out-of-sample classification accuracy |
| **ROC-AUC** | **0.9219** | Strong discrimination between high/low risk zones |
| **High-Risk Precision / Recall** | **0.80 / 0.80** | Balanced F1-score (`0.80`) on top 30% outage zones |

### Primary Risk Drivers (SHAP Feature Importance)
1. **Median Building Age (`51.7%` weight):** Older housing stock strongly correlates with aging distribution feeders and higher outage vulnerability.
2. **Overhead Line Ratio (`11.0%` weight):** Areas with above-ground wooden distribution poles face elevated exposure to wind and vegetation damage.
3. **Median Household Income (`10.5%` weight):** Lower-income neighborhoods exhibit compounded vulnerability and slower post-storm recovery dynamics.

![SHAP Feature Importance](outputs/shap_feature_importance.png)
![SHAP Beeswarm Plot](outputs/shap_beeswarm_plot.png)

---

## Dataset & Feature Engineering
* **Socioeconomic Baseline (`src/fetch_data.py`):** Extracted directly from the 2022 U.S. Census ACS 5-Year API for Greater Houston ZCTAs (`770xx`–`775xx`), including median household income (`B19013_001E`), median home value (`B25077_001E`), median year structure built (`B25035_001E`), and total population (`B01003_001E`).
* **Grid Infrastructure Features (`src/merge_grid_data.py`):** Engineers `median_building_age` and integrates physical grid vulnerability parameters (`overhead_line_ratio`, `substation_dist_km`, `vegetation_risk_index`) to classify top-30% annualized outage risk zones (`>= 29.27` outage hours/year).

---

## Repository Structure
```text
Grid-Equity-Model/
├── data/
│   ├── houston_census_baseline.csv       # Cleaned U.S. Census ACS 5-Year socioeconomic data
│   └── houston_grid_equity_master.csv    # Merged socioeconomic & grid infrastructure dataset
├── notebooks/                            # Exploratory data analysis sandbox
├── outputs/
│   ├── shap_feature_importance.png       # Global SHAP mean absolute importance bar chart
│   └── shap_beeswarm_plot.png            # Directional SHAP feature impact distribution
├── src/
│   ├── fetch_data.py                     # U.S. Census API ingestion & local Houston filtering
│   ├── merge_grid_data.py                # Feature engineering & grid vulnerability integration
│   └── train_model.py                    # XGBoost training, evaluation, & SHAP visualization
├── README.md
└── requirements.txt